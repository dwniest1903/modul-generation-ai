import hashlib
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

# 1. Setup Data & Vectorstore
docs = [
    Document(page_content="LangChain simplifies building LLM applications with modular components."),
    Document(page_content="RAG connects LLMs to external data sources to retrieve contextual knowledge."),
    Document(page_content="Vector databases store document embeddings for semantic similarity search."),
    Document(page_content="MultiQueryRetriever generates multiple perspectives of a prompt to improve search quality.")
]

embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url="http://localhost:11434")
vectorstore = Chroma.from_documents(docs, embeddings)
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

llm = ChatOllama(model="qwen2.5", temperature=0.7, base_url="http://localhost:11434")

# 2. Prompt Generator 3 Variasi Query
para_prompt = ChatPromptTemplate.from_messages([
    ("system", "Generate 3 different paraphrased versions of the input query to retrieve relevant documents. Return them one per line without numbering."),
    ("human", "{query}")
])
para_chain = para_prompt | llm | StrOutputParser()

# 3. Fungsi Deduplikasi Dokumen Berdasarkan Content Hash
def manual_multiquery_retriever(query: str) -> list[Document]:
    # A. Generate variasi query
    raw_queries = para_chain.invoke({"query": query})
    queries = [q.strip() for q in raw_queries.strip().split("\n") if q.strip()]
    queries.append(query)  # Sertakan query asli
    
    print(f"Generated Queries: {queries}\n")
    
    # B. Retrieve & Deduplicate
    seen_hashes = set()
    unique_docs = []
    
    for q in queries:
        retrieved_docs = base_retriever.invoke(q)
        for doc in retrieved_docs:
            # Hitung SHA256 hash dari isi konten
            content_hash = hashlib.sha256(doc.page_content.encode('utf-8')).hexdigest()
            if content_hash not in seen_hashes:
                seen_hashes.add(content_hash)
                unique_docs.append(doc)
                
    return unique_docs

# 4. Eksekusi
results = manual_multiquery_retriever("How does RAG work with vector search?")

print("=== EXERCISE 2 RESULT ===")
print(f"Total Unique Documents Retrieved: {len(results)}")
for i, d in enumerate(results):
    print(f"{i+1}. {d.page_content}")