import asyncio
from pathlib import Path
import sys
import httpx

BACKEND_DIR = Path(__file__).resolve().parent / "ai_backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.main import app


async def test_structured_logging():
    print("=== Uji Structured JSON Logging (Module 20.2) ===\n")
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=60.0) as client:
            r1 = await client.get("/health")
            print(f"\n[Client] /health -> Status: {r1.status_code}, X-Request-ID: {r1.headers.get('X-Request-ID')}\n")

            r2 = await client.post(
                "/v1/chat",
                headers={"X-API-Key": "dev-key-123"},
                json={
                    "messages": [{"role": "user", "content": "Sebutkan 1 alat musik dari Bali."}],
                    "model": "qwen2.5:1.5b",
                    "max_tokens": 25,
                },
            )
            print(f"\n[Client] /v1/chat -> Status: {r2.status_code}, X-Request-ID: {r2.headers.get('X-Request-ID')}, Latency: {r2.headers.get('X-Response-Time-Ms')} ms")


if __name__ == "__main__":
    asyncio.run(test_structured_logging())
