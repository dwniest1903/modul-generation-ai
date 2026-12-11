from dataclasses import dataclass
import json
import re
import httpx
from src.config import settings


@dataclass
class EvalScore:
    score: float  # 0.0 – 1.0
    reasoning: str
    passed: bool


JUDGE_MODEL = settings.default_chat_model  # "qwen2.5:1.5b" lokal


def _extract_json(raw_text: str) -> dict:
    """Ambil objek JSON dari keluaran LLM lokal secara aman."""
    text = raw_text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        return {"score": 0.0, "reasoning": f"Failed to parse JSON: {text[:80]}"}


def judge(system: str, user: str) -> EvalScore:
    """Call the local Ollama judge LLM and parse a structured score."""
    payload = {
        "model": JUDGE_MODEL,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 256},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(f"{settings.ollama_base_url}/api/chat", json=payload)
        resp.raise_for_status()
        content = resp.json()["message"]["content"]

    data = _extract_json(content)
    score = max(0.0, min(1.0, float(data.get("score", 0.0))))
    return EvalScore(
        score=round(score, 3),
        reasoning=str(data.get("reasoning", "")),
        passed=score >= 0.7,
    )


def eval_faithfulness(answer: str, context: str) -> EvalScore:
    """Every claim in the answer must be supported by the context."""
    return judge(
        system=(
            "Score whether the answer is fully grounded in the context.\n"
            "1.0 = every claim is supported. 0.0 = answer contradicts or ignores context.\n"
            'Return ONLY valid JSON: {"score": float, "reasoning": "one sentence"}'
        ),
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
    )


def eval_answer_relevance(question: str, answer: str) -> EvalScore:
    """The answer should directly and completely address the question."""
    return judge(
        system=(
            "Score how well the answer addresses the question.\n"
            "1.0 = completely and directly answers. 0.0 = irrelevant or evasive.\n"
            'Return ONLY valid JSON: {"score": float, "reasoning": "one sentence"}'
        ),
        user=f"Question: {question}\n\nAnswer: {answer}",
    )


def eval_hallucination(answer: str, context: str) -> EvalScore:
    """Detect whether the answer introduces facts not present in the context."""
    return judge(
        system=(
            "Check whether the answer introduces facts NOT present in the context.\n"
            "1.0 = no hallucination detected (all facts are in context). 0.0 = clear hallucination found.\n"
            'Return ONLY valid JSON: {"score": float, "reasoning": "one sentence", "hallucinated_claims": ["..."]}'
        ),
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
    )


def eval_conciseness(question: str, answer: str, ideal_words: int = 30) -> EvalScore:
    """Penalise unnecessary verbosity."""
    word_count = len(answer.split())
    ratio = min(ideal_words / max(word_count, 1), 1.0)
    llm_score = judge(
        system=(
            f"Score the answer's conciseness for the question. Ideal length is around {ideal_words} words.\n"
            "1.0 = perfectly concise. 0.0 = extremely verbose or padded.\n"
            'Return ONLY valid JSON: {"score": float, "reasoning": "one sentence"}'
        ),
        user=f"Question: {question}\n\nAnswer ({word_count} words): {answer}",
    )
    combined = 0.5 * llm_score.score + 0.5 * ratio
    return EvalScore(score=round(combined, 3), reasoning=llm_score.reasoning, passed=combined >= 0.7)


@dataclass
class RAGEvalCase:
    question: str
    context: str
    answer: str
    ground_truth: str


def run_eval_suite(cases: list[RAGEvalCase]) -> dict:
    results = []
    for case in cases:
        f_score = eval_faithfulness(case.answer, case.context)
        r_score = eval_answer_relevance(case.question, case.answer)
        h_score = eval_hallucination(case.answer, case.context)
        c_score = eval_conciseness(case.question, case.answer)

        results.append(
            {
                "question": case.question,
                "faithfulness": f_score.score,
                "answer_relevance": r_score.score,
                "hallucination": h_score.score,
                "conciseness": c_score.score,
                "judge_note": h_score.reasoning,
            }
        )

    metrics = ["faithfulness", "answer_relevance", "hallucination", "conciseness"]
    summary = {
        m: round(sum(r[m] for r in results) / len(results), 4)
        for m in metrics
    }
    summary["n"] = len(results)
    return {"summary": summary, "results": results}
