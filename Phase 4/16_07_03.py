from collections import defaultdict
import json
import re
import urllib.request
import numpy as np
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def embed_texts(
    texts: list[str],
    model: str = "nomic-embed-text",
    base_url: str = "http://localhost:11434",
) -> np.ndarray:
    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            embs = np.array(json.loads(resp.read().decode("utf-8"))["embeddings"], dtype=np.float32)
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            return embs / np.where(norms == 0, 1, norms)
    except urllib.error.HTTPError as e:
        if e.code == 404 and model != "qwen2.5:1.5b":
            return embed_texts(texts, model="qwen2.5:1.5b", base_url=base_url)
        raise


def generate_hypothesis(query: str, model: str = "qwen2.5:1.5b") -> str:
    payload = json.dumps(
        {
            "model": model,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 120},
            "messages": [
                {"role": "system", "content": "Write a 2-sentence factual answer passage directly addressing the question."},
                {"role": "user", "content": query},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))["message"]["content"].strip()


def rrf_merge(ranked_id_lists: list[list[str]], k: int = 60, top_n: int = 3) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for rlist in ranked_id_lists:
        for rank, doc_id in enumerate(rlist, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores, key=lambda d: scores[d], reverse=True)[:top_n]


CORPUS = [
    ("c1", "topic_hyde", "Hypothetical Document Embeddings (HyDE) synthesizes a hypothetical answer first to bridge query-document embedding asymmetry."),
    ("c2", "topic_bm25", "BM25 is a probabilistic sparse retrieval function based on exact term frequency and inverse document frequency (TF-IDF)."),
    ("c3", "topic_dense", "Dense vector retrieval maps text into continuous embedding spaces using neural encoders to capture semantic similarity."),
    ("c4", "topic_rrf", "Reciprocal Rank Fusion (RRF) combines rankings from heterogeneous retrievers using 1 / (k + rank) without score normalization."),
    ("c5", "topic_rerank", "Cross-encoder reranking scores query-document pairs jointly for high precision on the top candidates."),
    ("c6", "topic_chunk", "Overlapping recursive chunking preserves sentence context across split boundaries."),
]

EVAL_QUERIES = [
    ("BM25 TF-IDF sparse retrieval", "topic_bm25"),
    ("How do neural encoders capture semantic similarity in continuous vector spaces?", "topic_dense"),
    ("Why generate a fake answer passage before searching the database?", "topic_hyde"),
    ("How to merge rankings from keyword and vector search without normalizing scores?", "topic_rrf"),
    ("Jointly scoring query and document pairs to improve top result precision", "topic_rerank"),
    ("Preventing context loss at split boundaries when dividing text", "topic_chunk"),
]


if __name__ == "__main__":
    print("=" * 72)
    print("EXERCISE 3: 3-WAY RRF COMPARISON (BM25 + DENSE + HyDE)")
    print("=" * 72)

    chunk_ids = [c[0] for c in CORPUS]
    chunk_topics = {c[0]: c[1] for c in CORPUS}
    chunk_texts = [c[2] for c in CORPUS]

    # Index BM25 & Dense Matrix
    bm25 = BM25Okapi([tokenize(t) for t in chunk_texts])
    doc_matrix = embed_texts(chunk_texts)

    p3_scores = {"BM25": [], "Dense": [], "HyDE": [], "RRF (3-Way)": []}

    for idx, (query, expected_topic) in enumerate(EVAL_QUERIES, start=1):
        # (a) BM25 Ranking
        bm25_raw = bm25.get_scores(tokenize(query))
        bm25_rank = [chunk_ids[i] for i in np.argsort(bm25_raw)[::-1]]

        # (b) Dense Ranking
        q_vec = embed_texts([query])[0]
        dense_raw = doc_matrix @ q_vec
        dense_rank = [chunk_ids[i] for i in np.argsort(dense_raw)[::-1]]

        # (c) HyDE Ranking
        hyp_text = generate_hypothesis(query)
        h_vec = embed_texts([hyp_text])[0]
        hyde_raw = doc_matrix @ h_vec
        hyde_rank = [chunk_ids[i] for i in np.argsort(hyde_raw)[::-1]]

        # (d) RRF Merged Ranking
        rrf_top3 = rrf_merge([bm25_rank[:5], dense_rank[:5], hyde_rank[:5]], k=60, top_n=3)

        def calc_p3(top_ids: list[str]) -> float:
            return sum(1 for cid in top_ids[:3] if chunk_topics[cid] == expected_topic) / 3.0

        p3_scores["BM25"].append(calc_p3(bm25_rank))
        p3_scores["Dense"].append(calc_p3(dense_rank))
        p3_scores["HyDE"].append(calc_p3(hyde_rank))
        p3_scores["RRF (3-Way)"].append(calc_p3(rrf_top3))

        print(
            f"Q{idx}: BM25={p3_scores['BM25'][-1]:.2f} | "
            f"Dense={p3_scores['Dense'][-1]:.2f} | "
            f"HyDE={p3_scores['HyDE'][-1]:.2f} | "
            f"RRF={p3_scores['RRF (3-Way)'][-1]:.2f}"
        )

    print("\n" + "-" * 72)
    print(f"{'Retrieval Method':<20} {'Mean Precision@3':>18}")
    print("-" * 72)
    for method, vals in p3_scores.items():
        print(f"{method:<20} {sum(vals)/len(vals):>18.3f}")