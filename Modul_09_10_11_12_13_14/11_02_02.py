import chromadb
import ollama


# 1. Helper Function Embedding Lokal via Ollama (nomic-embed-text)
def embed_local(texts: list[str]) -> list[list[float]]:
    embeddings = []
    for text in texts:
        response = ollama.embeddings(model="nomic-embed-text", prompt=text)
        embeddings.append(response["embedding"])
    return embeddings


# 2. Hubungkan ke Persistent Client dan Collection yang Sudah Ada
PERSIST_PATH = "./chroma_db_store"
client = chromadb.PersistentClient(path=PERSIST_PATH)
collection = client.get_or_create_collection(
    name="ai_knowledge_base", metadata={"hnsw:space": "cosine"}
)

# --- 3. Filter by Metadata ($eq / pre-filter) ---
query = "how do I add knowledge to an LLM without retraining?"
q_embed = embed_local([query])[0]

results_filtered = collection.query(
    query_embeddings=[q_embed],
    n_results=3,
    where={"category": {"$eq": "technique"}},  # Pre-filtering metadata
    include=["documents", "distances"],
)

print("=== FILTERED QUERY RESULTS ===")
for doc, dist in zip(
    results_filtered["documents"][0], results_filtered["distances"][0]
):
    print(f" [{dist:.4f}] {doc}")
print("-" * 50)

# --- 4. Update Document & Embedding ---
updated_text = (
    "RAG retrieves external documents and injects them into the LLM context."
)
updated_embed = embed_local([updated_text])

collection.update(
    ids=["doc_0"],
    documents=[updated_text],
    embeddings=updated_embed,
)
print("Dokumen 'doc_0' berhasil diperbarui.")

# --- 5. Delete Document ---
collection.delete(ids=["doc_4"])
print(f"Setelah menghapus 'doc_4', jumlah dokumen: {collection.count()}")