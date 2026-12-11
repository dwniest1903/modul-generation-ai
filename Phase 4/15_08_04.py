from collections import defaultdict
from dataclasses import dataclass
import json
import urllib.request
import chromadb


@dataclass
class FusedResult:
    chunk_id: str
    doc_id: str
    text: str
    rrf_score: float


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


def generate_query_paraphrases(
    query: str,
    n: int = 3,
    model: str = "qwen2.5:1.5b",
    base_url: str = "http://localhost:11434",
) -> list[str]:
    """Gunakan LLM lokal untuk membuat n parafrase berbeda dari query."""
    prompt = f"""Generate {n} semantically different paraphrases of the following search query.
Return ONLY a JSON object with a "paraphrases" list of {n} strings.

Original Query: "{query}"
"""
    payload = json.dumps(
        {
            "model": model,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.4, "num_predict": 150},
            "messages": [
                {
                    "role": "system",
                    "content": 'Return valid JSON: {"paraphrases": ["...", "...", "..."]}',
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
            content = json.loads(resp.read().decode("utf-8"))["message"]["content"]
        parsed = json.loads(content)
        paraphrases = (
            parsed
            if isinstance(parsed, list)
            else (parsed.get("paraphrases") or list(parsed.values())[0])
        )
        return [str(p).strip() for p in paraphrases[:n] if str(p).strip()]
    except Exception:
        # Fallback jika parsing gagal
        return [
            f"Explain {query}",
            f"How does {query} work?",
            f"Details about {query}",
        ][:n]


def retrieve_with_rrf(
    query: str,
    collection,
    top_k: int = 3,
    rrf_k: int = 60,
) -> list[FusedResult]:
    """
    1. Ekspansi query menjadi 4 versi (1 asli + 3 parafrase).
    2. Embed semua versi & lakukan retrieval.
    3. Gabungkan peringkat dengan Reciprocal Rank Fusion (RRF).
    """
    paraphrases = generate_query_paraphrases(query, n=3)
    all_queries = [query] + paraphrases

    print("Expanded Queries:")
    for idx, q in enumerate(all_queries):
        label = "Original" if idx == 0 else f"Paraphrase {idx}"
        print(f"  [{label}] {q}")

    q_embeddings = embed_texts(all_queries)
    n_candidates = min(5, collection.count())

    rrf_scores: dict[str, float] = defaultdict(float)
    chunk_store: dict[str, tuple[str, str]] = {}

    for q_emb in q_embeddings:
        results = collection.query(
            query_embeddings=[q_emb],
            n_results=n_candidates,
            include=["documents", "metadatas"],
        )
        for rank, (cid, doc_text, meta) in enumerate(
            zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
            ),
            start=1,
        ):
            rrf_scores[cid] += 1.0 / (rrf_k + rank)
            chunk_store[cid] = (meta.get("doc_id", ""), doc_text)

    fused = [
        FusedResult(
            chunk_id=cid,
            doc_id=chunk_store[cid][0],
            text=chunk_store[cid][1],
            rrf_score=round(score, 5),
        )
        for cid, score in rrf_scores.items()
    ]
    fused.sort(key=lambda x: x.rrf_score, reverse=True)
    return fused[:top_k]


if __name__ == "__main__":
    print("=" * 65)
    print("EXERCISE 4: QUERY EXPANSION & RECIPROCAL RANK FUSION (RRF)")
    print("=" * 65)

    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection(
        name="rrf_demo", metadata={"hnsw:space": "cosine"}
    )

    sample_docs = [
        (
            "c1",
            "doc_rag",
            "Retrieval-Augmented Generation fetches relevant documents at inference time to ground LLM outputs.",
        ),
        (
            "c2",
            "doc_chunking",
            "Overlapping text chunks preserve sentence continuity across boundary splits.",
        ),
        (
            "c3",
            "doc_rrf",
            "Reciprocal Rank Fusion combines ranked lists from multiple queries without needing score normalization.",
        ),
        (
            "c4",
            "doc_hallucination",
            "Hallucinations are reduced when prompts instruct the model to rely strictly on retrieved context.",
        ),
    ]

    collection.add(
        ids=[d[0] for d in sample_docs],
        documents=[d[2] for d in sample_docs],
        embeddings=embed_texts([d[2] for d in sample_docs]),
        metadatas=[{"doc_id": d[1]} for d in sample_docs],
    )

    user_query = "How do we stop models from making up fake facts?"
    print(f"\nUser Query: '{user_query}'\n")

    final_results = retrieve_with_rrf(user_query, collection, top_k=3)

    print("\n--- Final Merged Results (Ranked by RRF Score) ---")
    for rank, item in enumerate(final_results, start=1):
        print(
            f"  #{rank} [RRF: {item.rrf_score:.5f}] ({item.doc_id}) -> {item.text}"
        )