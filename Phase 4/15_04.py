from dataclasses import dataclass
import json
import urllib.request
import chromadb


# ── Struktur Data ────────────────────────────────────────────────────────────
@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


# ── 1. Local Embedding via Ollama API ────────────────────────────────────────
def embed_texts(
    texts: list[str],
    model: str = "nomic-embed-text",
    base_url: str = "http://localhost:11434",
) -> list[list[float]]:
    """Embed a list of texts locally using Ollama's /api/embed endpoint."""
    BATCH_SIZE = 50
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        payload = json.dumps({"model": model, "input": batch}).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                all_embeddings.extend(data["embeddings"])
        except urllib.error.HTTPError as e:
            if e.code == 404 and model != "qwen2.5:1.5b":
                return embed_texts(texts, model="qwen2.5:1.5b", base_url=base_url)
            raise

    return all_embeddings


# ── 2. Retriever Pipeline ────────────────────────────────────────────────────
class RAGRetriever:
    """
    Retrieves relevant chunks from a ChromaDB collection.
    Supports semantic search and metadata pre-filtering.
    """

    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k most relevant chunks."""
        total_docs = self._collection.count()
        if total_docs == 0:
            return []

        q_embedding = embed_texts([query])[0]
        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, total_docs),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        results = self._collection.query(**query_kwargs)
        chunks = []

        # Cek jika hasil tidak kosong (misalnya akibat metadata_filter yang terlalu ketat)
        if not results["documents"] or not results["documents"][0]:
            return []

        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            similarity = 1 - (dist / 2)
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(similarity, 4),
                    metadata=meta,
                )
            )

        return sorted(chunks, key=lambda c: c.score, reverse=True)


# ── 3. Pengujian Retrieval Pipeline ──────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 15.4 - THE RETRIEVAL PIPELINE (LOCAL)")
    print("=" * 60)

    # Gunakan EphemeralClient (in-memory) untuk pengujian cepat
    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection(
        name="rag_retrieval_demo",
        metadata={"hnsw:space": "cosine"},
    )

    # Data sampel untuk diindeks
    sample_docs = [
        (
            "doc_chunking",
            0,
            "Chunking splits large documents into smaller pieces. Overlap preserves context across boundaries.",
            "architecture",
        ),
        (
            "doc_vector",
            0,
            "ChromaDB stores vector embeddings and supports cosine similarity search with metadata filtering.",
            "database",
        ),
        (
            "doc_hallucination",
            0,
            "Grounding LLM prompts with retrieved context significantly reduces factual hallucinations.",
            "generation",
        ),
    ]

    texts = [d[2] for d in sample_docs]
    embeddings = embed_texts(texts)

    collection.add(
        ids=[f"{d[0]}_{d[1]}" for d in sample_docs],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {"doc_id": d[0], "chunk_index": d[1], "category": d[3]}
            for d in sample_docs
        ],
    )

    retriever = RAGRetriever(collection)

    # Uji 1: Pencarian Semantik Umum
    query = "How does ChromaDB search vectors?"
    print(f"\n[Query 1]: '{query}'")
    results = retriever.retrieve(query, k=2)
    for r in results:
        print(f"  - Score: {r.score} | Doc: {r.doc_id} | Text: {r.text}")

    # Uji 2: Pencarian dengan Metadata Pre-filtering
    print(f"\n[Query 2 dengan Filter category='generation']:")
    filtered_results = retriever.retrieve(
        "How to prevent wrong answers?",
        k=2,
        metadata_filter={"category": {"$eq": "generation"}},
    )
    for r in filtered_results:
        print(f"  - Score: {r.score} | Doc: {r.doc_id} | Text: {r.text}")