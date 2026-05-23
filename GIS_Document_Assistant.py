import streamlit as st
import os
import json
import tempfile
from datetime import datetime
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma

st.set_page_config(page_title="GIS RAG Assistant", page_icon="🗺️", layout="wide")
st.title("🗺️ GIS Document Assistant")

# Sidebar: Configuration
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("Gemini API Key", type="password")
    uploaded_files = st.file_uploader("📄 Upload GIS PDFs", type="pdf", accept_multiple_files=True)

# if not api_key:
#     st.warning("⚠️ Enter your Gemini API key in the sidebar to proceed.")
#     st.stop()

# Initialize Models
llm = None
embeddings = None
if api_key:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key, temperature=0.3)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)

# Ingestion Logic

if api_key and uploaded_files:
    if uploaded_files and "vectorstore" not in st.session_state:
        with st.spinner("📚 Processing documents..."):
            all_chunks = []
            # Instead of just loading the file, map the temp path to the original name
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    loader = PyPDFLoader(tmp.name)
                    docs = loader.load()
                    
                    # Add the original name to metadata for each page
                    for doc in docs:
                        doc.metadata['source'] = uploaded_file.name 
            
                    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
                    all_chunks.extend(splitter.split_documents(docs))
            
            st.session_state.vectorstore = Chroma.from_documents(all_chunks, embeddings)
            st.success(f"✅ Indexed {len(all_chunks)} chunks.")

# Chat Logic
if "vectorstore" in st.session_state:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if question := st.chat_input("Ask your GIS question..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            # 1. Manual Retrieval
            docs = st.session_state.vectorstore.similarity_search(question, k=3)
            context = "\n\n".join([d.page_content for d in docs])
            
            # 2. Manual Prompt
            prompt = f"Use the context to answer: {context}\nQuestion: {question}"
            response = llm.invoke(prompt)
            answer = response.content
            
            # 3. JSON Logging (Bonus Feature)
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "question": question,
                "answer": answer,
                "sources": [{"file": d.metadata.get('source', 'unknown'), "page": d.metadata.get('page', 0) + 1} for d in docs]
            }
            with open("chat_history.json", "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

            st.write(answer)
            with st.expander("📚 Sources"):
                for src in log_entry['sources']:
                    st.write(f"- File: {os.path.basename(src['file'])}, Page: {src['page']}")
        
        st.session_state.messages.append({"role": "assistant", "content": answer})