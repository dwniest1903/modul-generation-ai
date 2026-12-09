import chromadb
import ollama


def embed_local(texts: list[str]) -> list[list[float]]:
    return [
        ollama.embeddings(model="nomic-embed-text", prompt=t)["embedding"]
        for t in texts
    ]


class MultiCollectionSearch:

    def __init__(self, client: chromadb.Client, collection_names: list[str]):
        self.client = client
        self.collections = [
            client.get_or_create_collection(name=name)
            for name in collection_names
        ]

    def search(self, query_text: str, top_k: int = 3) -> list[dict]:
        q_embed = embed_local([query_text])[0]
        merged_results = []

        for coll in self.collections:
            res = coll.query(
                query_embeddings=[q_embed],
                n_results=top_k,
                include=["documents", "distances", "metadatas"],
            )

            for doc, dist, meta, doc_id in zip(
                res["documents"][0],
                res["distances"][0],
                res["metadatas"][0],
                res["ids"][0],
            ):
                merged_results.append({
                    "id": doc_id,
                    "collection": coll.name,
                    "document": doc,
                    "distance": dist,
                    "metadata": meta,
                })

        # Urutkan berdasarkan jarak terkecil (Cosine Distance: makin kecil makin mirip)
        merged_results.sort(key=lambda x: x["distance"])
        return merged_results[:top_k]


print("\n=== EXERCISE 2 ===")
client = chromadb.Client()

# Buat 2 koleksi berbeda
c1 = client.get_or_create_collection("tech_docs")
c2 = client.get_or_create_collection("business_docs")

c1.add(
    ids=["t1"],
    documents=["RAG combines search with language models."],
    embeddings=embed_local(["RAG combines search with language models."]),
    metadatas=[{"type": "tech"}],
)
c2.add(
    ids=["b1"],
    documents=["RAG architecture reduces operational costs for enterprise AI."],
    embeddings=embed_local(
        ["RAG architecture reduces operational costs for enterprise AI."]
    ),
    metadatas=[{"type": "biz"}],
)

multi_search = MultiCollectionSearch(client, ["tech_docs", "business_docs"])
results = multi_search.search("How does RAG work?", top_k=2)

print("Unified Search Results:")
for r in results:
    print(
        f" - [{r['collection']}] Distance {r['distance']:.4f} | Document: {r['document']}"
    )