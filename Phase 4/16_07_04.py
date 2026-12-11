import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import urllib.request
import chromadb


@dataclass
class DashboardRow:
    case_id: int
    question: str
    ground_truth: str
    answer: str
    faithfulness: float
    answer_relevance: float
    context_recall: float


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


def ollama_chat(
    system: str,
    user: str,
    model: str = "qwen2.5:1.5b",
    max_tokens: int = 140,
    json_mode: bool = False,
) -> str:
    body: dict = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": max_tokens},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if json_mode:
        body["format"] = "json"
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))["message"]["content"].strip()


def judge_score(prompt: str) -> float:
    raw = ollama_chat(
        system='Score from 0.0 to 1.0. Return ONLY JSON: {"score": <float>}',
        user=prompt,
        max_tokens=64,
        json_mode=True,
    )
    try:
        val = float(json.loads(raw).get("score", 0.0))
        return round(min(max(val, 0.0), 1.0), 2)
    except Exception:
        m = re.search(r"\b(?:1\.0|1|0?\.\d+|0)\b", raw)
        return round(min(max(float(m.group(0)), 0.0), 1.0), 2) if m else 0.0


class RAGEvalDashboard:
    def __init__(self, collection):
        self.collection = collection
        self.rows: list[DashboardRow] = []

    def run(self, test_cases: list[dict]) -> list[DashboardRow]:
        self.rows.clear()
        q_embs = embed_texts([c["question"] for c in test_cases])

        for idx, (case, q_emb) in enumerate(zip(test_cases, q_embs), start=1):
            print(f"[{idx:02d}/{len(test_cases)}] Evaluating: {case['question'][:50]}...", flush=True)
            res = self.collection.query(
                query_embeddings=[q_emb],
                n_results=2,
                include=["documents", "distances"],
            )
            contexts = [
                doc
                for doc, dist in zip(res["documents"][0], res["distances"][0])
                if (1 - dist / 2) >= 0.35
            ]
            context_str = "\n".join(contexts) if contexts else "No relevant context found."

            answer = ollama_chat(
                system='Answer using ONLY the provided context. If missing, say "I don\'t have enough information."',
                user=f"Context:\n{context_str}\n\nQuestion: {case['question']}",
                max_tokens=120,
            )

            faith = judge_score(
                f"Is the Answer strictly supported by Context (1.0=yes, 0.0=hallucinated)?\nContext: {context_str}\nAnswer: {answer}"
            )
            rel = judge_score(
                f"Does the Answer directly address the Question (1.0=yes, 0.0=no)?\nQuestion: {case['question']}\nAnswer: {answer}"
            )
            recall = judge_score(
                f"Does the Context contain the Ground Truth facts (1.0=yes, 0.0=no)?\nGround Truth: {case['ground_truth']}\nContext: {context_str}"
            )

            self.rows.append(
                DashboardRow(
                    case_id=idx,
                    question=case["question"],
                    ground_truth=case["ground_truth"],
                    answer=answer,
                    faithfulness=faith,
                    answer_relevance=rel,
                    context_recall=recall,
                )
            )
        return self.rows

    def save_csv(self, filepath: str = "rag_eval_dashboard.csv") -> None:
        out_path = Path(filepath)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "case_id",
                    "question",
                    "ground_truth",
                    "answer",
                    "faithfulness",
                    "answer_relevance",
                    "context_recall",
                ],
            )
            writer.writeheader()
            for r in self.rows:
                writer.writerow(asdict(r))
        print(f"\n[Saved] Hasil evaluasi tersimpan ke: {out_path.resolve()}")

    def print_report(self) -> None:
        print("\n" + "=" * 82)
        print(f"{'ID':<4} {'Question':<44} {'Faith':>8} {'Relev':>8} {'Recall':>8}")
        print("-" * 82)
        for r in self.rows:
            q_short = (r.question[:41] + "...") if len(r.question) > 44 else r.question
            print(
                f"{r.case_id:<4} {q_short:<44} "
                f"{r.faithfulness:>8.2f} {r.answer_relevance:>8.2f} {r.context_recall:>8.2f}"
            )

        print("\n" + "=" * 54)
        print(f"{'Aggregate Metric':<22} {'Mean':>10} {'Min':>10} {'Max':>10}")
        print("-" * 54)
        for metric in ["faithfulness", "answer_relevance", "context_recall"]:
            vals = [getattr(r, metric) for r in self.rows]
            print(
                f"{metric:<22} {sum(vals)/len(vals):>10.3f} "
                f"{min(vals):>10.2f} {max(vals):>10.2f}"
            )
        print("=" * 54)


# ── Knowledge Base & 20 Test Cases ───────────────────────────────────────────
DOCS = [
    ("d1", "RAG consists of three stages: offline Indexing, online Retrieval, and online Generation."),
    ("d2", "Recommended chunk size is 256 to 512 tokens for technical docs and 128 to 256 tokens for Q&A."),
    ("d3", "A chunk overlap of 10 to 15 percent preserves context across split boundaries."),
    ("d4", "Stale index happens when the vector database is not updated with new or edited documents."),
    ("d5", "Cosine distance in ChromaDB ranges from 0 (identical) to 2 (opposite)."),
    ("d6", "HyDE generates a hypothetical answer document first and embeds it for retrieval."),
    ("d7", "Self-query retrieval parses natural language into a semantic query plus metadata filters."),
    ("d8", "Reciprocal Rank Fusion (RRF) uses the formula 1 / (k + rank) with default constant k = 60."),
    ("d9", "BM25 is a sparse keyword retrieval algorithm based on term frequency and inverse document frequency."),
    ("d10", "Multi-hop RAG performs iterative retrieval rounds when initial context is incomplete."),
]

TEST_CASES_20 = [
    {"question": "What are the three stages of RAG?", "ground_truth": "Indexing, Retrieval, and Generation."},
    {"question": "Which RAG stage runs offline?", "ground_truth": "Indexing runs offline."},
    {"question": "What chunk size works well for dense technical text?", "ground_truth": "256 to 512 tokens."},
    {"question": "What chunk size is recommended for Q&A?", "ground_truth": "128 to 256 tokens."},
    {"question": "How much overlap percentage is recommended?", "ground_truth": "10 to 15 percent."},
    {"question": "Why do we use chunk overlap?", "ground_truth": "To preserve context across split boundaries."},
    {"question": "What causes a stale index in RAG?", "ground_truth": "Not updating the vector database with new or edited documents."},
    {"question": "What is the range of cosine distance in ChromaDB?", "ground_truth": "From 0 (identical) to 2 (opposite)."},
    {"question": "What does a cosine distance of 0 mean in ChromaDB?", "ground_truth": "The vectors are identical."},
    {"question": "How does HyDE retrieve documents?", "ground_truth": "It generates a hypothetical answer document first and embeds it."},
    {"question": "What does self-query retrieval extract from user queries?", "ground_truth": "A semantic query and metadata filters."},
    {"question": "What is the RRF scoring formula?", "ground_truth": "1 / (k + rank)."},
    {"question": "What is the default constant k in RRF?", "ground_truth": "k = 60."},
    {"question": "Is BM25 a dense or sparse retrieval method?", "ground_truth": "Sparse keyword retrieval algorithm."},
    {"question": "What metrics does BM25 rely on?", "ground_truth": "Term frequency and inverse document frequency."},
    {"question": "When is multi-hop RAG needed?", "ground_truth": "When initial retrieved context is incomplete and requires iterative retrieval."},
    {"question": "What happens during online RAG stages?", "ground_truth": "Retrieval and Generation happen online."},
    {"question": "How does RRF avoid score normalization?", "ground_truth": "By scoring documents based on rank positions using 1 / (k + rank)."},
    {"question": "Who invented the Python programming language?", "ground_truth": "Guido van Rossum."},  # Out-of-domain check
    {"question": "What is the boiling point of water in Celsius?", "ground_truth": "100 degrees Celsius."},  # Out-of-domain check
]


if __name__ == "__main__":
    print("=" * 72)
    print("EXERCISE 4: RAG EVAL DASHBOARD (20 TEST CASES + CSV EXPORT)")
    print("=" * 72)

    client = chromadb.EphemeralClient()
    col = client.get_or_create_collection("dashboard_20", metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[d[0] for d in DOCS],
        documents=[d[1] for d in DOCS],
        embeddings=embed_texts([d[1] for d in DOCS]),
    )

    dashboard = RAGEvalDashboard(col)
    dashboard.run(TEST_CASES_20)
    dashboard.save_csv("Phase 4/rag_eval_dashboard.csv")
    dashboard.print_report()