import chromadb
import ollama


def embed_local(texts: list[str]) -> list[list[float]]:
    return [
        ollama.embeddings(model="nomic-embed-text", prompt=t)["embedding"]
        for t in texts
    ]


class TenantVectorStore:

    def __init__(self, persist_path: str = "./tenant_chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_path)

    def _get_tenant_collection(self, tenant_id: str):
        coll_name = f"tenant_{tenant_id}"
        return self.client.get_or_create_collection(
            name=coll_name, metadata={"hnsw:space": "cosine"}
        )

    def add_documents(
        self,
        tenant_id: str,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict] = None,
    ):
        coll = self._get_tenant_collection(tenant_id)
        embeddings = embed_local(documents)
        coll.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(
            f"[Tenant: {tenant_id}] Berhasil menyimpan {len(documents)} dokumen."
        )

    def search(
        self, tenant_id: str, query_text: str, top_k: int = 2
    ) -> list[dict]:
        coll = self._get_tenant_collection(tenant_id)
        q_embed = embed_local([query_text])[0]
        res = coll.query(
            query_embeddings=[q_embed],
            n_results=top_k,
            include=["documents", "distances"],
        )

        output = []
        for doc, dist in zip(res["documents"][0], res["distances"][0]):
            output.append({"document": doc, "distance": dist})
        return output


print("\n=== EXERCISE 3 ===")
tenant_store = TenantVectorStore()

# Isolasi Data Tenant A & Tenant B
tenant_store.add_documents(
    "tenant_A", ["a1"], ["Data rahasia proyek Alpha milik Tenant A."]
)
tenant_store.add_documents(
    "tenant_B", ["b1"], ["Data keuangan internal milik Tenant B."]
)

# Search Hanya di Lingkup Tenant A
results_a = tenant_store.search("tenant_A", "proyek Alpha")
print(f"Tenant A Query Result: {results_a}")