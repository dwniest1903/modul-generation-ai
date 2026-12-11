from dataclasses import dataclass
import json
import re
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
    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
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
        if not results["documents"] or not results["documents"][0]:
            return []

        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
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


# ── 3. LLM Reranker (Lokal via Ollama qwen2.5:1.5b) ──────────────────────────
def llm_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3,
    model: str = "qwen2.5:1.5b",
    base_url: str = "http://localhost:11434",
) -> list[RetrievedChunk]:
    """
    Use a local LLM (Ollama) to score each candidate chunk's relevance to the query.
    More accurate than embedding similarity alone.
    """
    if not chunks:
        return []

    candidate_texts = "\n\n".join(
        f"[Candidate {i + 1}]\n{chunk.text}" for i, chunk in enumerate(chunks)
    )

    prompt = f"""Score each candidate's relevance to the query on a scale of 0-10.
Return ONLY a JSON object with a "scores" array of integers, one per candidate, in exact order.
Example: {{"scores": [8, 2, 9, 1]}}

Query: {query}

Candidates:
{candidate_texts}"""

    payload = json.dumps(
        {
            "model": model,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": 128,
            },
            "messages": [
                {
                    "role": "system",
                    "content": 'Return only valid JSON in the format {"scores": [int, ...]}.',
                },
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req) as resp:
            resp_data = json.loads(resp.read().decode("utf-8"))
            content = resp_data["message"]["content"]

        raw = json.loads(content)
        if isinstance(raw, list):
            scores = raw
        elif isinstance(raw, dict):
            scores = raw.get("scores") or list(raw.values())[0]
        else:
            return chunks[:top_k]

        scores = [float(s) for s in scores]

    except (json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError):
        # Fallback regex jika output JSON terpotong atau tidak standar
        numbers = re.findall(r"\b(?:10|[0-9])\b", content if "content" in locals() else "")
        if len(numbers) >= len(chunks):
            scores = [float(n) for n in numbers[: len(chunks)]]
        else:
            print("[Warning] Gagal parsing skor LLM, kembali ke urutan embedding awal.")
            return chunks[:top_k]

    # Gabungkan skor dan urutkan dari tertinggi ke terendah
    scored = list(zip(chunks, scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    reranked = []
    for chunk, llm_score in scored[:top_k]:
        # Normalisasi skor 0-10 menjadi [0.0, 1.0]
        chunk.score = round(min(max(llm_score, 0.0), 10.0) / 10.0, 2)
        reranked.append(chunk)

    return reranked


# ── 4. Two-Stage Retrieval Pipeline ──────────────────────────────────────────
def retrieve_and_rerank(
    query: str,
    retriever: RAGRetriever,
    first_pass_k: int = 10,
    final_k: int = 3,
) -> list[RetrievedChunk]:
    """Two-stage retrieval: fetch more than needed, then rerank."""
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k)


# ── 5. Pengujian Pipeline ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 15.6 - TWO-STAGE RETRIEVAL & LLM RERANKING (LOCAL)")
    print("=" * 60)

    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection(
        name="rerank_demo", metadata={"hnsw:space": "cosine"}
    )

    docs = [
        (
            "doc_1",
            "Python is a popular programming language created by Guido van Rossum.",
        ),
        (
            "doc_2",
            "Reranking uses a cross-encoder or LLM-as-judge to re-score top-k candidates for higher precision.",
        ),
        (
            "doc_3",
            "Vector databases store high-dimensional embeddings for fast approximate nearest neighbor search.",
        ),
        (
            "doc_4",
            "First-pass embedding retrieval is fast but can miss subtle semantic nuances between query and document.",
        ),
        (
            "doc_5",
            "ChromaDB is an open-source embedding database written in Python and Rust.",
        ),
    ]

    embeddings = embed_texts([d[1] for d in docs])
    collection.add(
        ids=[d[0] for d in docs],
        documents=[d[1] for d in docs],
        embeddings=embeddings,
        metadatas=[{"doc_id": d[0], "chunk_index": 0} for d in docs],
    )

    retriever = RAGRetriever(collection)
    query = "Why do we need reranking after initial embedding search?"

    print(f"Query: '{query}'\n")
    print("--- Stage 1: Initial Embedding Retrieval (Top 4) ---")
    initial_results = retriever.retrieve(query, k=4)
    for r in initial_results:
        print(f"  [Emb Score: {r.score:.4f}] {r.doc_id}: {r.text}")

    print("\n--- Stage 2: After LLM Reranking (Top 2) ---")
    final_results = retrieve_and_rerank(
        query, retriever, first_pass_k=4, final_k=2
    )
    for r in final_results:
        print(f"  [LLM Score: {r.score:.2f}] {r.doc_id}: {r.text}")