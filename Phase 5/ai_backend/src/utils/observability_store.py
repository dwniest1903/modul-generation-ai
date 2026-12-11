from datetime import datetime, timedelta, timezone
from pathlib import Path
import random
import sqlite3
from typing import Optional
from src.utils.judge import eval_hallucination

OBS_DB_PATH = Path(__file__).resolve().parents[2] / "observability.db"

# Tarif referensi per 1.000 token (USD) untuk atribusi biaya
MODEL_PRICING_PER_1K = {
    "qwen2.5:1.5b": {"input": 0.0005, "output": 0.0015},
    "default": {"input": 0.0010, "output": 0.0020},
}


def init_obs_db(db_path: Path = OBS_DB_PATH) -> None:
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hallucination_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                question TEXT,
                answer TEXT,
                score REAL NOT NULL,
                is_hallucinated INTEGER NOT NULL,
                reasoning TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cost_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                model TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


class HallucinationMonitor:
    """Exercise 3: Sample production responses, run eval_hallucination, store in SQLite."""

    def __init__(self, sample_rate: float = 0.10, db_path: Path = OBS_DB_PATH):
        self.sample_rate = sample_rate
        self.db_path = db_path
        init_obs_db(db_path)

    def maybe_evaluate(
        self,
        question: str,
        answer: str,
        context: str,
        session_id: Optional[str] = None,
        force: bool = False,
    ) -> Optional[dict]:
        if not force and random.random() > self.sample_rate:
            return None

        res = eval_hallucination(answer=answer, context=context)
        is_hallucinated = 1 if res.score < 0.7 else 0
        now = datetime.now(timezone.utc).isoformat()

        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                """
                INSERT INTO hallucination_logs
                (session_id, question, answer, score, is_hallucinated, reasoning, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id or "anonymous", question, answer, res.score, is_hallucinated, res.reasoning, now),
            )
            conn.commit()

        return {
            "sampled": True,
            "score": res.score,
            "is_hallucinated": bool(is_hallucinated),
            "reasoning": res.reasoning,
        }

    def get_7day_rolling_rate(self) -> dict:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
        with sqlite3.connect(str(self.db_path)) as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) as total, COALESCE(SUM(is_hallucinated), 0) as flagged, COALESCE(AVG(score), 1.0) as avg_score
                FROM hallucination_logs
                WHERE created_at >= ?
                """,
                (cutoff,),
            ).fetchone()

        total, flagged, avg_score = int(row[0]), int(row[1]), float(row[2])
        rate = round(flagged / total, 4) if total > 0 else 0.0
        return {
            "window_days": 7,
            "sampled_responses": total,
            "hallucinated_count": flagged,
            "hallucination_rate": rate,
            "avg_faithfulness_score": round(avg_score, 4),
        }


class CostTracker:
    """Exercise 4: Record token usage & cost per LLM call, query by session or daily."""

    def __init__(self, db_path: Path = OBS_DB_PATH):
        self.db_path = db_path
        init_obs_db(db_path)

    def record(
        self,
        session_id: Optional[str],
        endpoint: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        rates = MODEL_PRICING_PER_1K.get(model, MODEL_PRICING_PER_1K["default"])
        cost = round((input_tokens / 1000.0) * rates["input"] + (output_tokens / 1000.0) * rates["output"], 6)
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                """
                INSERT INTO cost_logs (session_id, endpoint, model, input_tokens, output_tokens, cost_usd, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id or "anonymous", endpoint, model, input_tokens, output_tokens, cost, now),
            )
            conn.commit()
        return cost

    def get_session_cost(self, session_id: str) -> dict:
        with sqlite3.connect(str(self.db_path)) as conn:
            row = conn.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0), COALESCE(SUM(cost_usd), 0.0)
                FROM cost_logs
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
        return {
            "session_id": session_id,
            "llm_calls": int(row[0]),
            "total_input_tokens": int(row[1]),
            "total_output_tokens": int(row[2]),
            "total_cost_usd": round(float(row[3]), 6),
        }

    def get_daily_costs(self, days: int = 30) -> list[dict]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with sqlite3.connect(str(self.db_path)) as conn:
            rows = conn.execute(
                """
                SELECT SUBSTR(created_at, 1, 10) as day,
                       COUNT(*) as calls,
                       SUM(input_tokens) as input_tokens,
                       SUM(output_tokens) as output_tokens,
                       ROUND(SUM(cost_usd), 6) as total_cost_usd
                FROM cost_logs
                WHERE created_at >= ?
                GROUP BY day
                ORDER BY day DESC
                """,
                (cutoff,),
            ).fetchall()
        return [
            {
                "date": r[0],
                "llm_calls": int(r[1]),
                "input_tokens": int(r[2]),
                "output_tokens": int(r[3]),
                "total_cost_usd": float(r[4]),
            }
            for r in rows
        ]


hallucination_monitor = HallucinationMonitor(sample_rate=0.10)
cost_tracker = CostTracker()
