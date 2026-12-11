from dataclasses import dataclass
import json
import urllib.request
import chromadb


# ── Struktur Data ────────────────────────────────────────────────────────────
@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


# ── 1. Local Ollama Helpers (Embedding & Chat) ───────────────────────────────
def embed_texts(
    texts: list[str],
    model: str = "nomic-embed-text",
    base_url: str = "http://localhost:11434",
) -> list[list[float]]:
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


def generate_hypothetical_document(
    query: str,
    model: str = "qwen2.5:1.5b",
    base_url: str = "http://localhost:11434",
) -> str:
    """
    Ask the local LLM to write a short passage that WOULD answer this query.
    This passage is then used for retrieval instead of the query itself.
    """
    system_prompt = (
        "Write a short, factual passage (3-4 sentences) that would directly answer "
        "the given question. Write as if you are the ideal document that should be retrieved. "
        "Be specific and informative. Do not say 'this passage' - just write the content."
    )

    payload = json.dumps(
        {
            "model": model,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 200,
                "stop": ["\n\n\n", "Therefore, it is not possible"],
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Question: {query}"},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["message"]["content"].strip()


# ── 2. Retriever & HyDE Retrieval ────────────────────────────────────────────
class RAGRetriever:
    def __init__(self, collection):
        self._collection = collection


def hyde_retrieve(
    query: str,
    retriever: RAGRetriever,
    k: int = 5,
    use_both: bool = True,
) -> list[RetrievedChunk]:
    """
    HyDE retrieval:
    1. Generate a hypothetical answer document
    2. Embed the hypothesis
    3. Retrieve using the hypothesis embedding
    If use_both=True, also retrieve with the original query and merge results.
    """
    total_docs = retriever._collection.count()
    if total_docs == 0:
        return []

    n_results = min(k, total_docs)

    # 1. Generate hypothesis
    hypothesis = generate_hypothetical_document(query)
    clean_hyp = hypothesis.replace("\n", " ")
    print(f"\n[Generated Hypothesis]:\n  \"{clean_hyp}\"\n")

    # 2. Embed hypothesis (dan query asli jika use_both=True)
    h_embedding = embed_texts([hypothesis])[0]

    # 3. Retrieve with hypothesis embedding
    h_results = retriever._collection.query(
        query_embeddings=[h_embedding],
        n_results=n_results,
        include=["documents", "distances", "metadatas"],
    )

    chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()

    for text, dist, meta in zip(
        h_results["documents"][0],
        h_results["distances"][0],
        h_results["metadatas"][0],
    ):
        chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(1 - dist / 2, 4),
                    metadata=meta,
                )
            )

    if use_both:
        # Also retrieve with original query and add unique results
        q_embedding = embed_texts([query])[0]
        q_results = retriever._collection.query(
            query_embeddings=[q_embedding],
            n_results=n_results,
            include=["documents", "distances", "metadatas"],
        )
        for text, dist, meta in zip(
            q_results["documents"][0],
            q_results["distances"][0],
            q_results["metadatas"][0],
        ):
            chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                chunks.append(
                    RetrievedChunk(
                        text=text,
                        doc_id=meta.get("doc_id", ""),
                        chunk_index=meta.get("chunk_index", 0),
                        score=round(1 - dist / 2, 4),
                        metadata=meta,
                    )
                )

    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]


# ── 3. Pengujian HyDE ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 65)
    print("MODULE 16.1 - HyDE (HYPOTHETICAL DOCUMENT EMBEDDINGS)")
    print("=" * 65)

    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection(
        name="hyde_demo", metadata={"hnsw:space": "cosine"}
    )

    docs = [
        (
            "doc_hyde",
            "Hypothetical Document Embeddings (HyDE) bridges the lexical gap between brief user queries and dense documents by generating a synthetic answer passage first and embedding that passage for vector search.",
        ),
        (
            "doc_bm25",
            "BM25 is a classic keyword-based ranking algorithm that scores documents based on term frequency and inverse document frequency without neural embeddings.",
        ),
        (
            "doc_chunking",
            "Recursive character splitting divides text along natural paragraph and sentence boundaries to preserve semantic coherence.",
        ),
        (
            "doc_stale",
            "A stale vector index occurs when source documents are updated or deleted without re-running the embedding pipeline.",
        ),
    ]

    collection.add(
        ids=[d[0] for d in docs],
        documents=[d[1] for d in docs],
        embeddings=embed_texts([d[1] for d in docs]),
        metadatas=[{"doc_id": d[0], "chunk_index": 0} for d in docs],
    )

    retriever = RAGRetriever(collection)
    query = "How do you fix mismatch between short questions and long documents?"
    print(f"Original Query: '{query}'")

    results = hyde_retrieve(query, retriever, k=2, use_both=True)

    print("--- Top Retrieved Chunks via HyDE ---")
    for r in results:
        print(f"  [Score: {r.score:.4f}] ({r.doc_id}) -> {r.text}")