import asyncio
import json
from pathlib import Path
import sys
import httpx

BACKEND_DIR = Path(__file__).resolve().parent / "ai_backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.main import app


async def test_exercise_2_sessions():
    headers = {"X-API-Key": "dev-key-123"}
    session_id = "sesi_latihan_no2"

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=60.0) as client:
            print("=== Latihan 19.10 (No. 2): SQLite ConversationStore & GET /v1/sessions/{id} ===")
            # 1. Chat dengan session_id
            await client.post(
                "/v1/chat",
                headers=headers,
                json={
                    "messages": [{"role": "user", "content": "Apa itu alat musik Sape?"}],
                    "model": "qwen2.5:1.5b",
                    "max_tokens": 35,
                    "session_id": session_id,
                },
            )
            # 2. RAG dengan session_id yang sama
            await client.post(
                "/v1/rag/index",
                json={
                    "collection_name": "latihan2_col",
                    "documents": [{"text": "Tifa adalah alat musik pukul tradisional dari Papua dan Maluku.", "metadata": {"source": "modul.txt"}}],
                },
            )
            await client.post(
                "/v1/rag/query",
                json={
                    "query": "Dari mana asal Tifa?",
                    "collection_name": "latihan2_col",
                    "session_id": session_id,
                },
            )

            # 3. Ambil seluruh riwayat percakapan dari SQLite
            r_sess = await client.get(f"/v1/sessions/{session_id}")
            print("Status GET /v1/sessions:", r_sess.status_code)
            print(json.dumps(r_sess.json(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(test_exercise_2_sessions())
