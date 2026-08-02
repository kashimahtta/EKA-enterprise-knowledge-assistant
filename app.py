import os
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from config import OPENAI_API_KEY, has_openai_api_key
from vectorstore.rebuild_vectorstore import rebuild_vectorstore

st.set_page_config(page_title="Enterprise Knowledge Assistant", page_icon="🤖", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #07111f 0%, #102542 50%, #1e3a5f 100%);
        color: #f8fbff;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stFileUploader"] > label, div[data-testid="stTextInput"] > label {
        color: #f8fbff;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🤖 Enterprise Knowledge Assistant")
st.caption("Upload internal documents, build a searchable knowledge base, and ask questions in natural language.")

if not has_openai_api_key():
    st.warning(
        "OpenAI API key is not configured. Add your key to the .env file to enable embeddings and answers."
    )

with st.sidebar:
    st.header("📄 Document Workspace")
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDFs to build your knowledge base.",
    )

    if uploaded_files:
        os.makedirs("uploads", exist_ok=True)
        saved_files = []
        for uploaded_file in uploaded_files:
            destination = os.path.join("uploads", uploaded_file.name)
            with open(destination, "wb") as handle:
                handle.write(uploaded_file.getbuffer())
            saved_files.append(uploaded_file.name)
        st.success(f"Saved {len(saved_files)} file(s) to the uploads folder.")

    st.divider()
    if st.button("🔨 Build Knowledge Base", use_container_width=True):
        with st.spinner("Building your knowledge base..."):
            success = rebuild_vectorstore()
        if success:
            st.success("Knowledge base rebuilt successfully.")
        else:
            st.error("No PDF files were found in the uploads folder.")

    st.divider()
    st.caption("Tip: upload PDFs, build the index, then ask questions from the main panel.")

col1, col2 = st.columns([1.2, 0.8], gap="large")

with col1:
    st.subheader("Ask anything from your documents")
    question = st.text_input("Question", placeholder="Example: What is the company travel policy?")

    if st.button("Search", use_container_width=True):
        if not has_openai_api_key():
            st.error("Please configure your OpenAI API key first.")
            st.stop()

        if not question.strip():
            st.warning("Please enter a question.")
            st.stop()

        retriever = None
        try:
            embedding = OpenAIEmbeddings(model="text-embedding-3-small", api_key=OPENAI_API_KEY)
            db = FAISS.load_local("vectorstore/faiss_index", embedding, allow_dangerous_deserialization=True)
            retriever = db.as_retriever(search_kwargs={"k": 3})
        except Exception:
            st.error("The knowledge base is not ready yet. Upload documents and build the index first.")
            st.stop()

        with st.spinner("Searching your documents..."):
            docs = retriever.invoke(question)
            context = "\n\n".join(doc.page_content for doc in docs)
            prompt = ChatPromptTemplate.from_template(
                """
                You are an Enterprise Knowledge Assistant.
                Answer ONLY from the provided context.
                If the answer cannot be found in the context, reply:
                "I couldn't find this information in the uploaded documents."

                Context:
                {context}

                Question:
                {question}
                """
            )
            messages = prompt.format_messages(context=context, question=question)
            llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0, api_key=OPENAI_API_KEY)
            response = llm.invoke(messages)

        st.subheader("Answer")
        st.success(response.content)

        with st.expander("📄 Retrieved Context"):
            for i, doc in enumerate(docs, start=1):
                st.markdown(f"### Chunk {i}")
                st.write(doc.page_content)

with col2:
    st.subheader("How it works")
    st.markdown(
        """
        - Upload PDF files from the sidebar
        - Build the FAISS knowledge base
        - Ask questions and get grounded answers
        """
    )
    st.info("This version is optimized for quick setup and a polished experience.")