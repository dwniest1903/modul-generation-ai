import asyncio
import json
from pathlib import Path
import subprocess
import sys
import httpx

BACKEND_DIR = Path(__file__).resolve().parent / "ai_backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.main import app


async def verify_exercises_1_to_3():
    headers = {"X-API-Key": "dev-key-123"}
    session_id = "sesi_latihan_19_10"

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=60.0) as client:
            # --- Exercise 1: /v1/embed & batas maksimal 100 item ---
            print("=== Exercise 1: Uji POST /v1/embed & Validasi Max 100 Item ===")
            r_embed = await client.post("/v1/embed", json={"texts": ["Angklung Jawa Barat", "Gamelan Bali"]})
            data_embed = r_embed.json()
            print(f"Status Valid (2 teks): {r_embed.status_code} | Dimensi: {data_embed['dimensions']} | Jumlah vektor: {len(data_embed['embeddings'])}")

            r_embed_over = await client.post("/v1/embed", json={"texts": ["teks"] * 101})
            print(f"Status >100 teks (101 teks): {r_embed_over.status_code} (Pydantic validation rejected)")

            # --- Exercise 2: ConversationStore SQLite & GET /v1/sessions/{session_id} ---
            print("\n=== Exercise 2: Uji SQLite ConversationStore & GET /v1/sessions/{session_id} ===")
            await client.post(
                "/v1/chat",
                headers=headers,
                json={
                    "messages": [{"role": "user", "content": "Apa itu Sape?"}],
                    "model": "qwen2.5:1.5b",
                    "max_tokens": 35,
                    "session_id": session_id,
                },
            )
            await client.post(
                "/v1/rag/index",
                json={
                    "collection_name": "ex_col",
                    "documents": [{"text": "Tifa adalah alat musik pukul tradisional dari Papua dan Maluku.", "metadata": {"source": "modul.txt"}}],
                },
            )
            await client.post(
                "/v1/rag/query",
                json={
                    "query": "Dari mana asal Tifa?",
                    "collection_name": "ex_col",
                    "session_id": session_id,
                },
            )
            r_sess = await client.get(f"/v1/sessions/{session_id}")
            sess_data = r_sess.json()
            print(f"Status GET /v1/sessions/{session_id}: {r_sess.status_code} | Total Pesan Tersimpan: {sess_data['message_count']}")
            for m in sess_data["messages"]:
                print(f"  [{m['endpoint']}] {m['role']}: {m['content'][:60]}...")

            # --- Exercise 3: Prometheus Metrics (/metrics) ---
            print("\n=== Exercise 3: Uji Prometheus Metrics (/metrics) ===")
            r_metrics = await client.get("/metrics")
            print("Status /metrics:", r_metrics.status_code)
            for line in r_metrics.text.splitlines():
                if any(k in line for k in ("http_requests_total{", "http_request_duration_seconds_count", "llm_tokens_total{")):
                    print(" ", line)


def run_exercise_4_pytest():
    print("\n=== Exercise 4: Jalankan Integration Test Streaming SSE (pytest) ===")
    subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_streaming_integration.py", "-v"],
        cwd=str(BACKEND_DIR),
    )


if __name__ == "__main__":
    asyncio.run(verify_exercises_1_to_3())
    run_exercise_4_pytest()
