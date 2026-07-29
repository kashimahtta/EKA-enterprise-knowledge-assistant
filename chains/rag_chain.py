from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from config import OPENAI_API_KEY

# Load embedding model
embedding = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=OPENAI_API_KEY
)

# Load FAISS database
db = FAISS.load_local(
    "vectorstore/faiss_index",
    embedding,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever(search_kwargs={"k": 3})

# Load LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
    api_key=OPENAI_API_KEY
)

prompt = ChatPromptTemplate.from_template("""
You are an Enterprise Knowledge Assistant.

Answer the user's question only using the provided context.

If the answer is not found in the context, say:
"I couldn't find this information in the uploaded documents."

Context:
{context}

Question:
{question}
""")

while True:
    question = input("\nAsk a question (type 'exit' to quit): ")

    if question.lower() == "exit":
        break

    docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in docs)

    messages = prompt.format_messages(
        context=context,
        question=question
    )

    response = llm.invoke(messages)

    print("\nAnswer:\n")
    print(response.content)