import os
import chromadb
from chromadb.config import Settings
import ollama

# 1. Helper function untuk generate embedding lokal via Ollama (nomic-embed-text)
def embed_local(texts: list[str]) -> list[list[float]]:
    embeddings = []
    for text in texts:
        response = ollama.embeddings(
            model="nomic-embed-text",
            prompt=text
        )
        embeddings.append(response["embedding"])
    return embeddings

# 2. Persistent Client (Menyimpan database secara permanen di direktori lokal)
PERSIST_PATH = "./chroma_db_store"
client = chromadb.PersistentClient(path=PERSIST_PATH)

# 3. Get atau Create Collection dengan Metric Cosine Distance
collection = client.get_or_create_collection(
    name="ai_knowledge_base",
    metadata={"hnsw:space": "cosine"},  # Menggunakan cosine similarity
)

# 4. Data Dokumen, ID, dan Metadata
documents = [
    "RAG connects LLMs to external knowledge bases at inference time.",
    "Fine-tuning adapts model weights using task-specific training data.",
    "Prompt engineering guides LLM outputs without any model training.",
    "Vector databases index embeddings for fast similarity search.",
    "Agents use LLMs to plan and execute multi-step tasks with tools.",
]

ids = [f"doc_{i}" for i in range(len(documents))]
metadatas = [{"category": "technique", "index": i} for i in range(len(documents))]

# 5. Hitung Embeddings & Masukkan ke ChromaDB
print("Menghitung embeddings secara lokal...")
embeddings = embed_local(documents)

# Upsert/Add data ke Chroma Collection
collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas,
)

print(f"Collection size: {collection.count()} dokumen")
print("-" * 50)

# 6. Query Pencarian Vektor
query = "how do I add knowledge to an LLM without retraining?"
q_embed = embed_local([query])[0]

results = collection.query(
    query_embeddings=[q_embed],
    n_results=3,
    include=["documents", "distances", "metadatas"],
)

# 7. Tampilkan Hasil
print(f"Query: '{query}'\nTop results:")
for doc, dist, meta in zip(
    results["documents"][0],
    results["distances"][0],
    results["metadatas"][0],
):
    print(f" [{dist:.4f}] {doc}")
    print(f"  category: {meta['category']}")