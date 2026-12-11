import json
import time
import urllib.request
import uuid
import chromadb


def embed_texts(
    texts: list[str],
    model: str = "nomic-embed-text",
    base_url: str = "http://localhost:11434",
) -> list[list[float]]:
    """Embed a list of texts locally using Ollama's /api/embed endpoint."""
    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))["embeddings"]
    except urllib.error.HTTPError as e:
        if e.code == 404 and model != "qwen2.5:1.5b":
            return embed_texts(texts, model="qwen2.5:1.5b", base_url=base_url)
        raise


class VectorMemory:
    """
    Stores past conversation turns in a vector database (ChromaDB)
    so relevant historical interactions can be retrieved semantically.
    """

    def __init__(
        self,
        collection_name: str = "conversation_vector_memory",
        persist_dir: str | None = None,
    ):
        if persist_dir:
            self._client = chromadb.PersistentClient(path=persist_dir)
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_turn(
        self, user_msg: str, assistant_msg: str, session_id: str = "default"
    ) -> str:
        """Store a user-assistant exchange as a single searchable memory entry."""
        turn_id = f"turn_{uuid.uuid4().hex[:8]}"
        combined_text = f"User: {user_msg}\nAssistant: {assistant_msg}"
        embedding = embed_texts([combined_text])[0]

        self._collection.add(
            ids=[turn_id],
            documents=[combined_text],
            embeddings=[embedding],
            metadatas=[
                {
                    "session_id": session_id,
                    "timestamp": time.time(),
                }
            ],
        )
        return turn_id

    def recall(
        self,
        query: str,
        k: int = 3,
        min_score: float = 0.4,
        session_id: str | None = None,
    ) -> list[dict]:
        """Semantically retrieve relevant past turns for the current query."""
        total = self._collection.count()
        if total == 0:
            return []

        q_emb = embed_texts([query])[0]
        query_kwargs: dict = {
            "query_embeddings": [q_emb],
            "n_results": min(k, total),
            "include": ["documents", "distances", "metadatas"],
        }
        if session_id:
            query_kwargs["where"] = {"session_id": {"$eq": session_id}}

        results = self._collection.query(**query_kwargs)
        if not results["documents"] or not results["documents"][0]:
            return []

        memories = []
        for doc, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            similarity = round(1 - (dist / 2), 4)
            if similarity >= min_score:
                memories.append(
                    {
                        "text": doc,
                        "score": similarity,
                        "session_id": meta.get("session_id"),
                    }
                )
        return memories


if __name__ == "__main__":
    print("=" * 65)
    print("MODULE 17.6 - VECTOR MEMORY (SEMANTIC HISTORY RETRIEVAL)")
    print("=" * 65)

    vmem = VectorMemory()

    # Simpan beberapa riwayat percakapan lampau
    vmem.add_turn(
        "What database should we use for local vector search?",
        "ChromaDB is lightweight and runs completely locally in Python.",
        session_id="sess_01",
    )
    vmem.add_turn(
        "Which local LLM model are we running on Ollama?",
        "We are using qwen2.5:1.5b for generation and nomic-embed-text for embeddings.",
        session_id="sess_01",
    )
    vmem.add_turn(
        "What time is the team standup meeting tomorrow?",
        "The daily standup meeting starts at 9:00 AM.",
        session_id="sess_01",
    )

    # Uji pencarian memori semantik
    query = "Remind me which embedding model and LLM we chose earlier?"
    print(f"\nQuery: '{query}'\n")
    recalled = vmem.recall(query, k=2)

    print("Recalled Memories:")
    for item in recalled:
        print(f"  [Score: {item['score']:.4f}]\n{item['text']}\n")