from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys
import httpx

BACKEND_DIR = Path(__file__).resolve().parent / "ai_backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.utils.judge import RAGEvalCase, run_eval_suite


def load_conversation_pairs(db_path: Path, limit: int = 50) -> list[dict]:
    """Load up to limit user-assistant pairs from SQLite conversations.db."""
    if not db_path.exists():
        return []
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, session_id, role, content FROM session_messages ORDER BY id ASC"
        ).fetchall()

    pairs = []
    i = 0
    while i < len(rows) - 1 and len(pairs) < limit:
        if rows[i]["role"] == "user" and rows[i + 1]["role"] == "assistant":
            pairs.append(
                {
                    "session_id": rows[i]["session_id"],
                    "question": rows[i]["content"],
                    "answer": rows[i + 1]["content"],
                }
            )
            i += 2
        else:
            i += 1
    return pairs


def send_slack_alert(webhook_url: str, report_date: str, alerts: list[dict]) -> None:
    message = (
        f":warning: *Nightly GenAI Eval Alert ({report_date})*\n"
        + "\n".join(f"• {a['metric']} dropped to *{a['score']:.3f}* (threshold: 0.750)" for a in alerts)
    )
    if not webhook_url:
        print("\n[Slack Webhook Dry-Run] SLACK_WEBHOOK_URL belum diset. Pesan yang akan dikirim:")
        print(message)
        return
    with httpx.Client(timeout=10.0) as client:
        resp = client.post(webhook_url, json={"text": message})
        print(f"\n[Slack Webhook Sent] Status: {resp.status_code}")


def run_nightly_eval_job(max_pairs: int = 50) -> None:
    print("=== Latihan 20.8 (No. 2): Automated Nightly Evaluation Job ===\n")
    db_path = BACKEND_DIR / "conversations.db"
    pairs = load_conversation_pairs(db_path, limit=max_pairs)

    if not pairs:
        # Seed minimal fallback pairs if conversations.db is still empty
        pairs = [
            {
                "session_id": "nightly_seed_1",
                "question": "Dari mana asal alat musik Tifa?",
                "answer": "Tifa adalah alat musik pukul tradisional dari Papua dan Maluku.",
            }
        ]

    # Evaluasi maksimal 3 sampel terbaru pada demo lokal agar cepat selesai (tetap mendukung hingga 50 pasangan)
    sample_pairs = pairs[-3:]
    print(f"Total pasangan ditemukan di SQLite: {len(pairs)} (mengevaluasi {len(sample_pairs)} pasangan untuk demo cepat)...")

    eval_cases = [
        RAGEvalCase(
            question=p["question"],
            context=p["answer"],
            answer=p["answer"],
            ground_truth=p["answer"],
        )
        for p in sample_pairs
    ]

    report = run_eval_suite(eval_cases)
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    report["run_date"] = today_str
    report["pairs_loaded_from_sqlite"] = len(pairs)

    out_dir = BACKEND_DIR / "eval_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"eval_{today_str}.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nLaporan disimpan ke: {out_file}")
    print(json.dumps(report["summary"], indent=2))

    # Cek jika ada metrik < 0.75
    alerts = [
        {"metric": m, "score": score}
        for m, score in report["summary"].items()
        if m != "n" and score < 0.75
    ]
    if alerts:
        send_slack_alert(os.environ.get("SLACK_WEBHOOK_URL", ""), today_str, alerts)
    else:
        print("\nSemua metrik >= 0.75. Tidak ada alert Slack yang perlu dikirim.")


if __name__ == "__main__":
    run_nightly_eval_job(max_pairs=50)
