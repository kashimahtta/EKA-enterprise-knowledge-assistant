from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load all PDFs
loader = PyPDFDirectoryLoader("data/pdfs")
documents = loader.load()

print(f"Total pages loaded: {len(documents)}")

# Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print(f"Total chunks created: {len(chunks)}")

# Show first chunk
print("\nFirst Chunk:\n")
print(chunks[0].page_content)