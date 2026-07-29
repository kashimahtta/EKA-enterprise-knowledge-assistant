from langchain_community.document_loaders import PyPDFDirectoryLoader

# Folder containing all PDFs
loader = PyPDFDirectoryLoader("data/pdfs")

# Load all PDF documents
documents = loader.load()

# Print information
print(f"Total pages loaded: {len(documents)}")

# Display the first page
if documents:
    print("\nFirst Page Content:\n")
    print(documents[0].page_content[:500])  # First 500 characters