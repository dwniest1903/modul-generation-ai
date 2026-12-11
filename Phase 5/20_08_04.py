import asyncio
import json
from pathlib import Path
import sys
import httpx

BACKEND_DIR = Path(__file__).resolve().parent / "ai_backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.main import app


async def test_exercise_4_cost_attribution():
    print("=== Latihan 20.8 (No. 4): Cost Attribution System (/analytics/cost & /analytics/cost/daily) ===\n")
    headers = {"X-API-Key": "dev-key-123"}
    target_session = "sesi_biaya_gaby_01"

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=60.0) as client:
            # Kirim 2 request chat pada session_id yang sama agar biaya terakumulasi
            for prompt in ["Sebutkan 1 alat musik dari Jawa Barat.", "Sebutkan 1 alat musik dari Sumatera Barat."]:
                await client.post(
                    "/v1/chat",
                    headers=headers,
                    json={
                        "messages": [{"role": "user", "content": prompt}],
                        "model": "qwen2.5:1.5b",
                        "max_tokens": 25,
                        "session_id": target_session,
                    },
                )

            # 1. Cek GET /analytics/cost?session_id=X
            r_sess = await client.get("/analytics/cost", params={"session_id": target_session})
            print(f"=== 1. GET /analytics/cost?session_id={target_session} ===")
            print("Status:", r_sess.status_code)
            print(json.dumps(r_sess.json(), indent=2))

            # 2. Cek GET /analytics/cost/daily (30 hari terakhir)
            r_daily = await client.get("/analytics/cost/daily")
            print("\n=== 2. GET /analytics/cost/daily (Last 30 Days) ===")
            print("Status:", r_daily.status_code)
            print(json.dumps(r_daily.json(), indent=2))


if __name__ == "__main__":
    asyncio.run(test_exercise_4_cost_attribution())
