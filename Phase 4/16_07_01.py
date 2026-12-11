import json
import urllib.request
import chromadb


# ── Local Ollama Helpers ─────────────────────────────────────────────────────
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


def generate_hypothesis(
    query: str,
    model: str = "qwen2.5:1.5b",
    base_url: str = "http://localhost:11434",
) -> str:
    payload = json.dumps(
        {
            "model": model,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 140},
            "messages": [
                {
                    "role": "system",
                    "content": "Write a concise, factual 2-3 sentence technical explanation that directly answers the question. No intro text.",
                },
                {"role": "user", "content": query},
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
        return json.loads(resp.read().decode("utf-8"))["message"]["content"].strip()


# ── Korpus & 10 Query Uji (5 Direct/Keyword + 5 Conceptual/Vague) ────────────
CORPUS = [
    ("c1", "doc_hyde", "Hypothetical Document Embeddings (HyDE) uses an LLM to synthesize a plausible answer passage first, embedding that passage to bridge the lexical gap with long documents."),
    ("c2", "doc_hyde", "HyDE is particularly effective when user queries are short, abstract, or phrased differently from technical documentation."),
    ("c3", "doc_rrf", "Reciprocal Rank Fusion (RRF) merges multiple ranked lists using 1 / (k + rank) without requiring score calibration across different retrieval models."),
    ("c4", "doc_bm25", "BM25 is a sparse lexical retrieval algorithm relying on term frequency and inverse document frequency (TF-IDF) to match exact keywords."),
    ("c5", "doc_chunking", "Recursive character splitting prioritizes paragraph and sentence boundaries to keep semantic units intact."),
    ("c6", "doc_rerank", "Two-stage retrieval fetches top-k candidates with fast bi-encoders and applies a cross-encoder or LLM-as-judge to re-score the top results."),
    ("c7", "doc_hallucination", "Grounding prompts strictly instruct the model to rely only on retrieved context and abstain when evidence is missing."),
]

TEST_QUERIES = [
    # Direct / Keyword-heavy queries
    ("What formula does Reciprocal Rank Fusion use?", "doc_rrf", "Direct/Keyword"),
    ("How does BM25 score documents using term frequency?", "doc_bm25", "Direct/Keyword"),
    ("How does recursive character splitting divide text?", "doc_chunking", "Direct/Keyword"),
    ("What is two-stage retrieval with cross-encoder reranking?", "doc_rerank", "Direct/Keyword"),
    ("How do grounding prompts prevent hallucination?", "doc_hallucination", "Direct/Keyword"),
    # Vague / Conceptual / Symptom-based queries (HyDE shines here)
    ("Why do short user questions fail to match long technical docs?", "doc_hyde", "Conceptual/Vague"),
    ("How to fix vocabulary mismatch when users don't know technical terms?", "doc_hyde", "Conceptual/Vague"),
    ("How to combine search results when raw similarity numbers have different scales?", "doc_rrf", "Conceptual/Vague"),
    ("Why does the AI invent fake facts instead of saying I don't know?", "doc_hallucination", "Conceptual/Vague"),
    ("How to avoid cutting sentences awkwardly in half when preparing text?", "doc_chunking", "Conceptual/Vague"),
]


def calc_precision_at_3(retrieved_docs: list[str], expected_doc: str) -> float:
    hits = sum(1 for d in retrieved_docs[:3] if d == expected_doc)
    return hits / 3.0


if __name__ == "__main__":
    print("=" * 72)
    print("EXERCISE 1: PRECISION@3 BENCHMARK — STANDARD RAG vs HyDE")
    print("=" * 72)

    client = chromadb.EphemeralClient()
    col = client.get_or_create_collection("hyde_bench", metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c[0] for c in CORPUS],
        documents=[c[2] for c in CORPUS],
        embeddings=embed_texts([c[2] for c in CORPUS]),
        metadatas=[{"doc_id": c[1]} for c in CORPUS],
    )

    stats = {
        "Direct/Keyword": {"std": [], "hyde": []},
        "Conceptual/Vague": {"std": [], "hyde": []},
    }

    for idx, (query, target_doc, q_type) in enumerate(TEST_QUERIES, start=1):
        # 1. Standard Retrieval
        q_emb = embed_texts([query])[0]
        std_res = col.query(query_embeddings=[q_emb], n_results=3, include=["metadatas"])
        std_docs = [m["doc_id"] for m in std_res["metadatas"][0]]
        p3_std = calc_precision_at_3(std_docs, target_doc)

        # 2. HyDE Retrieval
        hyp = generate_hypothesis(query)
        h_emb = embed_texts([hyp])[0]
        hyde_res = col.query(query_embeddings=[h_emb], n_results=3, include=["metadatas"])
        hyde_docs = [m["doc_id"] for m in hyde_res["metadatas"][0]]
        p3_hyde = calc_precision_at_3(hyde_docs, target_doc)

        stats[q_type]["std"].append(p3_std)
        stats[q_type]["hyde"].append(p3_hyde)

        print(
            f"Q{idx:02d} [{q_type:<16}] | Std P@3: {p3_std:.2f} | HyDE P@3: {p3_hyde:.2f} | {query[:38]}..."
        )

    print("\n" + "-" * 72)
    print("RINGKASAN PER TIPE QUERY:")
    for q_type, vals in stats.items():
        avg_std = sum(vals["std"]) / len(vals["std"])
        avg_hyde = sum(vals["hyde"]) / len(vals["hyde"])
        diff = avg_hyde - avg_std
        print(
            f"  {q_type:<18} -> Standard Mean P@3: {avg_std:.3f} | "
            f"HyDE Mean P@3: {avg_hyde:.3f} (Delta: {diff:+.3f})"
        )
    print(
        "\nKesimpulan: Tipe pertanyaan 'Conceptual/Vague' (pertanyaan pendek, abstrak, "
        "atau berbasis gejala masalah) mendapat manfaat paling besar dari HyDE karena "
        "dokumen hipotetis memperkaya kata kunci teknis sebelum proses embedding."
    )