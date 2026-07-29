import os
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.prompts import ChatPromptTemplate

from config import OPENAI_API_KEY
from vectorstore.rebuild_vectorstore import rebuild_vectorstore

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Enterprise Knowledge Assistant")
st.write("Ask questions about your company documents.")

# --------------------------------------------------
# Upload PDFs
# --------------------------------------------------

uploaded_files = st.file_uploader(
    "Upload Company Documents",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    os.makedirs("uploads", exist_ok=True)

    for uploaded_file in uploaded_files:

        with open(
            os.path.join("uploads", uploaded_file.name),
            "wb"
        ) as f:

            f.write(uploaded_file.getbuffer())

    st.success(f"{len(uploaded_files)} file(s) uploaded successfully!")

# --------------------------------------------------
# Build Knowledge Base
# --------------------------------------------------

if st.button("🔨 Build Knowledge Base"):

    with st.spinner("Building Knowledge Base..."):

        success = rebuild_vectorstore()

    if success:

        st.success("✅ Knowledge Base Built Successfully!")

        st.info("You can now ask questions.")

    else:

        st.error("No PDF files found in the uploads folder.")

# --------------------------------------------------
# Load Embedding Model
# --------------------------------------------------

embedding = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=OPENAI_API_KEY
)

# --------------------------------------------------
# Load Vector Database
# --------------------------------------------------

retriever = None

try:

    db = FAISS.load_local(
        "vectorstore/faiss_index",
        embedding,
        allow_dangerous_deserialization=True
    )

    retriever = db.as_retriever(
        search_kwargs={"k": 3}
    )

except Exception:

    st.warning(
        "Knowledge Base not found.\n\nUpload PDFs and click **Build Knowledge Base** first."
    )

# --------------------------------------------------
# Load LLM
# --------------------------------------------------

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
    api_key=OPENAI_API_KEY
)

# --------------------------------------------------
# Prompt Template
# --------------------------------------------------

prompt = ChatPromptTemplate.from_template("""
You are an Enterprise Knowledge Assistant.

Answer ONLY from the provided context.

If the answer cannot be found in the context, reply:

"I couldn't find this information in the uploaded documents."

Context:
{context}

Question:
{question}
""")

# --------------------------------------------------
# Question Input
# --------------------------------------------------

question = st.text_input(
    "Ask your question"
)

# --------------------------------------------------
# Search
# --------------------------------------------------

if st.button("Search"):

    if retriever is None:

        st.error("Please build the Knowledge Base first.")

        st.stop()

    if question.strip() == "":

        st.warning("Please enter a question.")

        st.stop()

    with st.spinner("Searching documents..."):

        docs = retriever.invoke(question)

        context = "\n\n".join(
            doc.page_content for doc in docs
        )

        messages = prompt.format_messages(
            context=context,
            question=question
        )

        response = llm.invoke(messages)

    st.subheader("Answer")

    st.success(response.content)

    with st.expander("📄 Retrieved Context"):

        for i, doc in enumerate(docs, start=1):

            st.markdown(f"### Chunk {i}")

            st.write(doc.page_content)