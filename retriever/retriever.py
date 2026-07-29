from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from config import OPENAI_API_KEY

# Load embedding model
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=OPENAI_API_KEY
)

# Load FAISS database
db = FAISS.load_local(
    "vectorstore/faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

# Create retriever
retriever = db.as_retriever(
    search_kwargs={"k": 3}
)

# Ask a question
query = input("Enter your question: ")

# Retrieve relevant documents
results = retriever.invoke(query)

print("\nTop Matching Results:\n")

for i, doc in enumerate(results, start=1):
    print(f"Result {i}")
    print("-" * 50)
    print(doc.page_content)
    print()