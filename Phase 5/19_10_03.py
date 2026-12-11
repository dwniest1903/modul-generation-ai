import asyncio
from pathlib import Path
import sys
import httpx

BACKEND_DIR = Path(__file__).resolve().parent / "ai_backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.main import app


async def test_exercise_3_prometheus():
    headers = {"X-API-Key": "dev-key-123"}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=60.0) as client:
            print("=== Latihan 19.10 (No. 3): Prometheus Metrics (/metrics) ===")
            # Picu 1 request chat agar counter llm_tokens_total bertambah
            await client.post(
                "/v1/chat",
                headers=headers,
                json={
                    "messages": [{"role": "user", "content": "Halo!"}],
                    "model": "qwen2.5:1.5b",
                    "max_tokens": 15,
                },
            )

            r_metrics = await client.get("/metrics")
            print("Status /metrics:", r_metrics.status_code)
            print("\n--- Cuplikan Metrik Prometheus ---")
            for line in r_metrics.text.splitlines():
                if any(k in line for k in ("http_requests_total{", "http_request_duration_seconds_count", "llm_tokens_total{")):
                    print(line)


if __name__ == "__main__":
    asyncio.run(test_exercise_3_prometheus())
