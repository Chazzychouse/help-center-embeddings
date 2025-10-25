import bs4 
from langchain_community.document_loaders import WebBaseLoader
import json
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma

EMBEDDING_MODEL = "mxbai-embed-large"
PERSIST_DIRECTORY = f"./chroma_db_{EMBEDDING_MODEL.replace(':', '_')}"

if os.path.exists(PERSIST_DIRECTORY) and os.listdir(PERSIST_DIRECTORY):
    print("Loading existing vectorstore...")
    local_embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=local_embeddings
    )
    print("Vectorstore loaded successfully!")
else:
    print("Creating new vectorstore...")
    bs4_strainer = bs4.SoupStrainer(class_="documentation-body")
    urls = json.load(open("urls.json"))["urls"]
    loader = WebBaseLoader(
        web_paths=urls,
        bs_kwargs={"parse_only": bs4_strainer},
    )
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, add_start_index=True
    )
    all_splits = text_splitter.split_documents(docs)
    local_embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma.from_documents(
        documents=all_splits, 
        embedding=local_embeddings,
        persist_directory=PERSIST_DIRECTORY
    )
    print("Vectorstore created and saved!")

retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 3, "fetch_k": 10})
llm = OllamaLLM(model="llama3.2:1b")

print("Help Center Assistant")
print("Ask me anything about the documentation! Type 'quit' or 'exit' to stop.\n")

while True:
    question = input("You: ").strip()
    
    if question.lower() in ['quit', 'exit', 'q']:
        print("Goodbye!")
        break
    
    if not question:
        continue
    
    try:
        print("Searching documentation...")
        retrieved_docs = retriever.invoke(question)
        
        context = ' '.join([doc.page_content for doc in retrieved_docs])
        
        print("Thinking...")
        response = llm.invoke(f"""Answer the question according to the context briefly and helpfully:
        Question: {question}
        Context: {context}
        
        If the context doesn't contain enough information to answer the question, say so politely and suggest what information might be helpful.
        """)
        
        print(f"\nAssistant: {response}\n")
        
    except Exception as e:
        print(f"Sorry, I encountered an error: {e}\n")