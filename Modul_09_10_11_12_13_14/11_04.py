import os
import ollama
from dotenv import load_dotenv
import weaviate
import weaviate.classes as wvc
from weaviate.classes.query import Filter

load_dotenv()


# 1. Helper Function Embedding Lokal via Ollama (nomic-embed-text)
def embed_local(texts: list[str]) -> list[list[float]]:
    embeddings = []
    for text in texts:
        response = ollama.embeddings(model="nomic-embed-text", prompt=text)
        embeddings.append(response["embedding"])
    return embeddings


# 2. Sampel Data Dokumen
documents = [
    {
        "text": "RAG connects LLMs to external knowledge bases.",
        "source": "guide",
        "category": "ai",
    },
    {
        "text": "Fine-tuning updates model weights on task-specific data.",
        "source": "guide",
        "category": "ai",
    },
    {
        "text": "ChromaDB and Weaviate are open-source vector databases.",
        "source": "docs",
        "category": "database",
    },
]

# 3. Konek ke Local Weaviate Instance (Port 8085)
try:
    client = weaviate.connect_to_local(port=8085, grpc_port=50051)
    print("Berhasil terhubung ke server lokal Weaviate!")

    # 4. Buat Schema Collection "AIDocument" (jika belum ada)
    if not client.collections.exists("AIDocument"):
        client.collections.create(
            name="AIDocument",
            properties=[
                wvc.config.Property(
                    name="text", data_type=wvc.config.DataType.TEXT
                ),
                wvc.config.Property(
                    name="source", data_type=wvc.config.DataType.TEXT
                ),
                wvc.config.Property(
                    name="category", data_type=wvc.config.DataType.TEXT
                ),
            ],
            vectorizer_config=wvc.config.Configure.Vectorizer.none(),
        )
        print("Collection 'AIDocument' berhasil dibuat.")

    collection = client.collections.get("AIDocument")

    # 5. Insert Objects dengan Vektor Lokal
    print("Mengunggah dokumen & vektor lokal...")
    with collection.batch.dynamic() as batch:
        for doc in documents:
            vector_embedding = embed_local([doc["text"]])[0]
            batch.add_object(
                properties={
                    "text": doc["text"],
                    "source": doc["source"],
                    "category": doc["category"],
                },
                vector=vector_embedding,
            )

    # 6. Vector Search (Near Vector)
    q_vec = embed_local(["external knowledge for LLMs"])[0]
    vec_results = collection.query.near_vector(
        near_vector=q_vec, limit=3, return_properties=["text", "source"]
    )

    print("\n--- Vector Search Results ---")
    for obj in vec_results.objects:
        print(f" - {obj.properties.get('text')} (Source: {obj.properties.get('source')})")

    # 7. Hybrid Search (Combine BM25 Keyword + Vector)
    hybrid_results = collection.query.hybrid(
        query="external knowledge LLM",
        vector=q_vec,
        alpha=0.5,
        limit=3,
    )

    print("\n--- Hybrid Search Results (BM25 + Vector) ---")
    for obj in hybrid_results.objects:
        print(f" - {obj.properties.get('text')}")

    # 8. Metadata Filtered Search
    filtered_results = collection.query.near_vector(
        near_vector=embed_local(["vector database"])[0],
        limit=3,
        filters=Filter.by_property("category").equal("ai"),
    )

    print("\n--- Filtered Results (category == 'ai') ---")
    for obj in filtered_results.objects:
        print(f" - {obj.properties.get('text')}")

    client.close()

except Exception as e:
    print(f"\n[Catatan]: Gagal terhubung ke Weaviate.\nError info: {e}")