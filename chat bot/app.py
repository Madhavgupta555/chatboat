import os
import streamlit as st
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA, LLMChain
from langchain.agents import Tool, AgentExecutor, LLMSingleActionAgent, AgentOutputParser
from langchain.prompts import StringPromptTemplate
from langchain.tools import DuckDuckGoSearchRun
from langchain.utilities import WikipediaAPIWrapper
from langchain.schema import AgentAction, AgentFinish
from typing import ClassVar, List, Union
from pydantic import BaseModel
import re

# Load your OpenAI API key
openai_key = st.secrets["OPENAI_API_KEY"]

# Initialize tools
search = DuckDuckGoSearchRun()
wikipedia = WikipediaAPIWrapper()

# Streamlit UI
st.title("🔍 Fact Check Chatbot with Document Analysis")
st.markdown("Upload documents and ask questions to compare against web sources")

# File upload with multiple format support
uploaded_files = st.file_uploader("Upload documents (PDF or TXT)", 
                                 type=["pdf", "txt"],
                                 accept_multiple_files=True)

document_chunks = []
vectorstore = None

if uploaded_files:
    for uploaded_file in uploaded_files:
        file_path = f"temp_{uploaded_file.name}"
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        try:
            if uploaded_file.name.endswith('.pdf'):
                loader = PyPDFLoader(file_path)
            else:
                loader = TextLoader(file_path)
            
            pages = loader.load_and_split()
            text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            chunks = text_splitter.split_documents(pages)
            document_chunks.extend(chunks)
            
            os.remove(file_path)
        except Exception as e:
            st.error(f"Error processing {uploaded_file.name}: {str(e)}")
    
    if document_chunks:
        embeddings = OpenAIEmbeddings(openai_api_key=openai_key)
        vectorstore = FAISS.from_documents(document_chunks, embeddings)
        st.success(f"Processed {len(document_chunks)} document chunks from {len(uploaded_files)} files")

# Custom prompt template for fact-checking
class FactCheckPromptTemplate(StringPromptTemplate, BaseModel):
    template: str = """
    You are a fact-checking assistant. Your task is to:
    1. Analyze the user's question
    2. Compare information from uploaded documents with web sources
    3. Identify discrepancies and verify facts
    
    Context from uploaded documents:
    {document_context}
    
    Web search results:
    {web_context}
    
    Question: {input}
    
    Provide your response with:
    - Summary of information from documents
    - Summary of information from web
    - Fact-check analysis highlighting any discrepancies
    - Confidence level in the accuracy (High/Medium/Low)
    """
    
    def format(self, **kwargs) -> str:
        return self.template.format(**kwargs)

# Agent setup
if vectorstore:
    # Document QA tool
    document_qa = RetrievalQA.from_chain_type(
        llm=ChatOpenAI(openai_api_key=openai_key, temperature=0),
        chain_type="stuff",
        retriever=vectorstore.as_retriever(),
        return_source_documents=True
    )
    
    # Tools for the agent
    tools = [
        Tool(
            name="Document Search",
            func=lambda q: document_qa.run(q),
            description="Useful for finding information in uploaded documents"
        ),
        Tool(
            name="Web Search",
            func=search.run,
            description="Useful for finding current information from the web"
        ),
        Tool(
            name="Wikipedia",
            func=wikipedia.run,
            description="Useful for getting factual information from Wikipedia"
        )
    ]
    
    # Custom output parser
    class FactCheckOutputParser(AgentOutputParser):
        def parse(self, llm_output: str) -> Union[AgentAction, AgentFinish]:
            if "Final Answer:" in llm_output:
                return AgentFinish(
                    return_values={"output": llm_output.split("Final Answer:")[-1].strip()},
                    log=llm_output
                )
            regex = r"Action\s*\d*\s*:(.*?)\nAction\s*\d*\s*Input\s*\d*\s*:[\s]*(.*)"
            match = re.search(regex, llm_output, re.DOTALL)
            if not match:
                raise ValueError(f"Could not parse LLM output: `{llm_output}`")
            action = match.group(1).strip()
            action_input = match.group(2)
            return AgentAction(tool=action, tool_input=action_input.strip(" ").strip('"'), log=llm_output)
    
    # Chat interface
    user_query = st.text_input("Ask a question to fact-check against documents and web sources:")
    
    if user_query:
        # Get document context
        doc_result = document_qa.run(user_query)
        doc_context = doc_result['result']
        doc_sources = "\n".join([d.page_content for d in doc_result['source_documents']][:3])
        
        # Get web context
        web_context = search.run(user_query)
        
        # Create fact-check prompt
        prompt = FactCheckPromptTemplate(
            input_variables=["document_context", "web_context", "input"],
            document_context=doc_sources,
            web_context=web_context,
            input=user_query
        )
        
        # Run fact-check analysis
        llm = ChatOpenAI(openai_api_key=openai_key, temperature=0.2)
        fact_check_chain = LLMChain(llm=llm, prompt=prompt)
        response = fact_check_chain.run({
            "document_context": doc_sources,
            "web_context": web_context,
            "input": user_query
        })
        
        # Display results
        st.markdown("### 🔍 Fact-Check Analysis")
        st.markdown(response)
        
        st.markdown("### 📄 Document Sources (Excerpts)")
        st.write(doc_sources)
        
        st.markdown("### 🌐 Web Sources")
        st.write(web_context)