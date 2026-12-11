from dataclasses import dataclass
import json
import re
import urllib.request
import chromadb


# ── 1. Struktur Data Evaluasi & RAG ──────────────────────────────────────────
@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float      # 0-1: answer supported by context
    answer_relevance: float  # 0-1: answer addresses the question
    context_recall: float    # 0-1: context contains ground truth info


# ── 2. Local Ollama Helpers (Embedding & Chat) ───────────────────────────────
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
    temperature: float = 0.0,
    max_tokens: int = 180,
    json_mode: bool = False,
    base_url: str = "http://localhost:11434",
) -> str:
    body: dict = {
        "model": model,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "stop": ["\n\n\n\n"],
        },
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if json_mode:
        body["format"] = "json"

    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["message"]["content"].strip()


def _parse_score_json(raw_text: str) -> float:
    """Helper tangguh untuk mengekstrak skor float [0.0 - 1.0] dari output LLM lokal."""
    try:
        data = json.loads(raw_text)
        val = float(data.get("score", 0.0))
        return round(min(max(val, 0.0), 1.0), 3)
    except (json.JSONDecodeError, TypeError, ValueError):
        match = re.search(r"\b(?:1\.0|1|0?\.\d+|0)\b", raw_text)
        if match:
            return round(min(max(float(match.group(0)), 0.0), 1.0), 3)
        return 0.0


# ── 3. Tiga Metrik Evaluasi RAG (RAGAS-Style) ────────────────────────────────
def evaluate_faithfulness(
    answer: str, context: str, model: str = "qwen2.5:1.5b"
) -> float:
    """
    Score how faithfully the answer is grounded in the context.
    1.0 = every claim in the answer is supported by context
    0.0 = answer contains claims not in context
    """
    system = """Score how faithfully the answer is grounded ONLY in the provided context.
1.0 = every claim in the answer is supported by the context (or it correctly states info is missing).
0.0 = answer makes up claims not present in the context.
Return ONLY valid JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}"""

    raw = ollama_chat(
        system=system,
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
        model=model,
        temperature=0.0,
        max_tokens=128,
        json_mode=True,
    )
    return _parse_score_json(raw)


def evaluate_answer_relevance(
    question: str, answer: str, model: str = "qwen2.5:1.5b"
) -> float:
    """Score how well the answer addresses the question."""
    system = """Score how well and directly the answer addresses the user's question.
1.0 = directly and completely answers the question.
0.0 = completely off-topic or refuses to answer.
Return ONLY valid JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}"""

    raw = ollama_chat(
        system=system,
        user=f"Question: {question}\n\nAnswer: {answer}",
        model=model,
        temperature=0.0,
        max_tokens=128,
        json_mode=True,
    )
    return _parse_score_json(raw)


def evaluate_context_recall(
    context: str, ground_truth: str, model: str = "qwen2.5:1.5b"
) -> float:
    """Score whether the context contains the key information from ground truth."""
    system = """Score how much of the ground truth facts are present inside the retrieved context.
1.0 = all key facts from ground truth appear in the context.
0.0 = none of the ground truth facts appear in the context.
Return ONLY valid JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}"""

    raw = ollama_chat(
        system=system,
        user=f"Ground truth: {ground_truth}\n\nContext:\n{context}",
        model=model,
        temperature=0.0,
        max_tokens=128,
        json_mode=True,
    )
    return _parse_score_json(raw)


# ── 4. Simple Local RAG Pipeline untuk Diuji ─────────────────────────────────
class SimpleLocalRAGPipeline:
    def __init__(self, collection, model: str = "qwen2.5:1.5b"):
        self.collection = collection
        self.model = model

    def query(self, question: str, k: int = 2) -> dict:
        q_emb = embed_texts([question])[0]
        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=min(k, self.collection.count()),
            include=["documents", "distances", "metadatas"],
        )

        sources = []
        context_blocks = []
        for doc, dist, meta in zip(
            res["documents"][0], res["distances"][0], res["metadatas"][0]
        ):
            score = round(1 - dist / 2, 4)
            if score >= 0.35:
                sources.append(
                    {"doc_id": meta["doc_id"], "text": doc, "score": score}
                )
                context_blocks.append(f"[{meta['doc_id']}] {doc}")

        context_str = (
            "\n\n".join(context_blocks)
            if context_blocks
            else "No relevant context found."
        )

        system_prompt = (
            "Answer the user's question using ONLY the provided context. "
            'If the context does not contain the answer, say "I don\'t have enough information to answer that."'
        )
        answer = ollama_chat(
            system=system_prompt,
            user=f"Context:\n{context_str}\n\nQuestion: {question}",
            model=self.model,
            temperature=0.1,
            max_tokens=200,
        )

        return {
            "question": question,
            "answer": answer,
            "context_text": context_str,
            "sources": sources,
        }


# ── 5. Evaluation Runner & Report Printer ────────────────────────────────────
def run_rag_eval(
    test_cases: list[dict], pipeline: SimpleLocalRAGPipeline
) -> list[RAGEvalResult]:
    """
    Run evaluation across a test set.
    Each test case: {"question": str, "ground_truth": str}
    """
    results = []
    for idx, case in enumerate(test_cases, start=1):
        print(f"Evaluating case {idx}/{len(test_cases)}: '{case['question']}'...")
        output = pipeline.query(case["question"])
        context = output["context_text"]

        faithfulness = evaluate_faithfulness(output["answer"], context)
        answer_relevance = evaluate_answer_relevance(
            case["question"], output["answer"]
        )
        context_recall = evaluate_context_recall(
            context, case["ground_truth"]
        )

        results.append(
            RAGEvalResult(
                question=case["question"],
                answer=output["answer"],
                context=context,
                ground_truth=case["ground_truth"],
                faithfulness=faithfulness,
                answer_relevance=answer_relevance,
                context_recall=context_recall,
            )
        )
    return results


def print_eval_report(results: list[RAGEvalResult]) -> None:
    print("\n" + "=" * 50)
    print(f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
    print("-" * 50)
    for metric in ["faithfulness", "answer_relevance", "context_recall"]:
        scores = [getattr(r, metric) for r in results]
        print(
            f"{metric:<22}{sum(scores)/len(scores):>8.3f}"
            f"{min(scores):>8.3f}{max(scores):>8.3f}"
        )
    print("-" * 50)
    print(f"Total evaluated: {len(results)} questions\n")

    for i, r in enumerate(results, start=1):
        print(f"[Case {i}] Q: {r.question}")
        print(f"  Answer   : {r.answer}")
        print(
            f"  Scores   : Faithfulness={r.faithfulness:.2f} | "
            f"Relevance={r.answer_relevance:.2f} | Recall={r.context_recall:.2f}\n"
        )


if __name__ == "__main__":
    print("=" * 65)
    print("MODULE 16.6 - RAG EVALUATION FRAMEWORK (LOCAL RAGAS-STYLE)")
    print("=" * 65)

    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection(
        name="rag_eval_demo", metadata={"hnsw:space": "cosine"}
    )

    docs = [
        (
            "doc_hyde",
            "HyDE (Hypothetical Document Embeddings) generates a synthetic answer passage first and embeds it to improve vector retrieval.",
        ),
        (
            "doc_rrf",
            "Reciprocal Rank Fusion (RRF) merges multiple ranked lists using the formula 1 / (k + rank) with default k=60.",
        ),
        (
            "doc_chunking",
            "An overlap of 10 to 15 percent preserves context across chunk boundaries.",
        ),
    ]

    collection.add(
        ids=[d[0] for d in docs],
        documents=[d[1] for d in docs],
        embeddings=embed_texts([d[1] for d in docs]),
        metadatas=[{"doc_id": d[0]} for d in docs],
    )

    pipeline = SimpleLocalRAGPipeline(collection)

    test_cases = [
        {
            "question": "What is the default smoothing constant k in Reciprocal Rank Fusion?",
            "ground_truth": "The default smoothing constant k in Reciprocal Rank Fusion is 60.",
        },
        {
            "question": "How does HyDE improve vector search?",
            "ground_truth": "HyDE generates a hypothetical answer passage first and embeds that passage for retrieval.",
        },
        {
            "question": "What is the capital city of France?",
            "ground_truth": "Paris is the capital of France.",
        },
    ]

    eval_results = run_rag_eval(test_cases, pipeline)
    print_eval_report(eval_results)