import json
import urllib.request
import chromadb


def recursive_split_texts(
    text: str, chunk_size: int, overlap: int
) -> list[str]:
    separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(t: str, seps: list[str]) -> list[str]:
        if not seps or len(t) <= chunk_size:
            return [t]
        sep = seps[0]
        parts = t.split(sep) if sep else list(t)
        res, curr = [], ""
        for p in parts:
            cand = (curr + sep + p) if curr else p
            if len(cand) > chunk_size and curr:
                res.append(curr)
                curr = p
            else:
                curr = cand
        if curr:
            res.append(curr)

        final = []
        for c in res:
            if len(c) > chunk_size:
                final.extend(_split(c, seps[1:]))
            else:
                final.append(c)
        return final

    raw = _split(text, separators)
    out = []
    for i, c in enumerate(raw):
        if i > 0 and overlap > 0:
            prev = raw[i - 1]
            c = (prev[-overlap:] if len(prev) > overlap else prev) + c
        out.append(c)
    return out


def embed_texts(
    texts: list[str],
    model: str = "nomic-embed-text",
    base_url: str = "http://localhost:11434",
) -> list[list[float]]:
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


# ── Korpus 5 Dokumen ─────────────────────────────────────────────────────────
CORPUS = {
    "doc_indexing": (
        "Indexing is the offline stage of RAG. Raw documents are split into chunks, "
        "converted into vector embeddings, and stored inside a vector database. "
        "A stale index occurs when new or updated documents have not been re-indexed."
    ),
    "doc_chunking": (
        "Chunking is the most impactful design decision in a RAG system. "
        "A chunk size of 256 to 512 tokens works best for dense technical documentation, "
        "while 128 to 256 tokens is optimal for short Q&A pairs. "
        "Using an overlap of 10 to 15 percent preserves context across chunk boundaries."
    ),
    "doc_retrieval": (
        "During online retrieval, the user query is embedded into the same vector space "
        "and compared using cosine similarity. Metadata pre-filtering narrows down candidates "
        "before vector distance calculation."
    ),
    "doc_reranking": (
        "Initial embedding retrieval is fast but can miss fine-grained semantic relevance. "
        "Reranking applies a cross-encoder or LLM-as-judge to score the top-k candidates "
        "and reorder them before injecting context into the prompt."
    ),
    "doc_hallucination": (
        "Hallucination happens when the language model ignores retrieved context and relies "
        "on parametric training memory. Strict system instructions and minimum similarity "
        "score thresholds help keep answers grounded in source documents."
    ),
}

# ── 10 Hand-Labelled Query-Target Pairs ──────────────────────────────────────
EVAL_QA = [
    ("What happens during the offline indexing stage?", "doc_indexing"),
    ("What is a stale index in RAG?", "doc_indexing"),
    ("What chunk size is recommended for Q&A?", "doc_chunking"),
    ("Why do we add overlap between chunks?", "doc_chunking"),
    ("How does online retrieval match a query to documents?", "doc_retrieval"),
    ("What is the purpose of metadata pre-filtering?", "doc_retrieval"),
    ("Why use a reranker after embedding search?", "doc_reranking"),
    ("Which models are used for reranking candidates?", "doc_reranking"),
    ("Why do LLMs hallucinate in RAG pipelines?", "doc_hallucination"),
    ("How can prompt design prevent hallucinations?", "doc_hallucination"),
]


def evaluate_chunk_size(chunk_size: int) -> dict:
    overlap = int(chunk_size * 0.12)
    client = chromadb.EphemeralClient()
    col = client.get_or_create_collection(
        name=f"eval_{chunk_size}", metadata={"hnsw:space": "cosine"}
    )

    ids, docs, metas = [], [], []
    for doc_id, text in CORPUS.items():
        chunks = recursive_split_texts(text, chunk_size, overlap)
        for idx, c in enumerate(chunks):
            ids.append(f"{doc_id}_{idx}")
            docs.append(c)
            metas.append({"doc_id": doc_id})

    col.add(ids=ids, documents=docs, embeddings=embed_texts(docs), metadatas=metas)

    queries = [q for q, _ in EVAL_QA]
    q_embs = embed_texts(queries)

    hits_at_1 = 0
    precision_at_3_scores = []

    for (query, expected_doc), q_emb in zip(EVAL_QA, q_embs):
        res = col.query(
            query_embeddings=[q_emb],
            n_results=min(3, len(docs)),
            include=["metadatas"],
        )
        retrieved_docs = [m["doc_id"] for m in res["metadatas"][0]]

        if retrieved_docs and retrieved_docs[0] == expected_doc:
            hits_at_1 += 1

        # Precision@3: proporsi dari top-3 chunk yang berasal dari dokumen target
        relevant_in_top3 = sum(1 for d in retrieved_docs if d == expected_doc)
        precision_at_3_scores.append(relevant_in_top3 / len(retrieved_docs))

    return {
        "chunk_size": chunk_size,
        "total_chunks": len(docs),
        "hit_rate_at_1": round(hits_at_1 / len(EVAL_QA), 2),
        "mean_precision_at_3": round(
            sum(precision_at_3_scores) / len(precision_at_3_scores), 3
        ),
    }


if __name__ == "__main__":
    print("=" * 65)
    print("EXERCISE 3: CHUNK SIZE BENCHMARK (256 vs 512 vs 1024 CHARS)")
    print("=" * 65)

    for size in [256, 512, 1024]:
        metrics = evaluate_chunk_size(size)
        print(
            f"Chunk Size: {metrics['chunk_size']:<4} | "
            f"Total Chunks: {metrics['total_chunks']:<2} | "
            f"Hit@1: {metrics['hit_rate_at_1']:.2f} | "
            f"Mean Precision@3: {metrics['mean_precision_at_3']:.3f}"
        )