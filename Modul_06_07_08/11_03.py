import os
import ollama
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()


# 1. Helper function embedding lokal via Ollama (nomic-embed-text)
def embed_local(texts: list[str]) -> list[list[float]]:
    embeddings = []
    for text in texts:
        response = ollama.embeddings(model="nomic-embed-text", prompt=text)
        embeddings.append(response["embedding"])
    return embeddings


# 2. Inisialisasi koneksi ke Pinecone
# Pastikan PINECONE_API_KEY sudah terpasang di file .env
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
INDEX_NAME = "ai-knowledge-base"

# 3. Buat indeks jika belum ada
# Catatan: nomic-embed-text menghasilkan 768 dimensi vektor
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=768,  # Disesuaikan dari 1536 ke 768 untuk nomic-embed-text
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

index = pc.Index(INDEX_NAME)

# 4. Upsert Vektor ke Pinecone
documents = [
    {"id": "d1", "text": "RAG connects LLMs to external knowledge bases."},
    {
        "id": "d2",
        "text": "Fine-tuning updates model weights on task-specific data.",
    },
    {"id": "d3", "text": "ChromaDB is an open-source local vector database."},
]

vectors = [
    {
        "id": doc["id"],
        "values": embed_local([doc["text"]])[0],
        "metadata": {"text": doc["text"], "source": "guide"},
    }
    for doc in documents
]

index.upsert(vectors=vectors)
print("Index Stats:")
print(index.describe_index_stats())
print("-" * 50)

# 5. Query Pencarian Vektor Standard
query_text = "how to add external knowledge to an LLM?"
q_vector = embed_local([query_text])[0]

results = index.query(
    vector=q_vector,
    top_k=3,
    include_metadata=True,
)

print(f"Query: '{query_text}'\nStandard Query Results:")
for match in results["matches"]:
    print(f" [{match['score']:.4f}] {match['metadata']['text']}")
print("-" * 50)

# 6. Query dengan Metadata Filter
filtered = index.query(
    vector=q_vector,
    top_k=3,
    filter={"source": {"$eq": "guide"}},
    include_metadata=True,
)

print("Filtered Query Results ($eq guide):")
for match in filtered["matches"]:
    print(f" [{match['score']:.4f}] {match['metadata']['text']}")