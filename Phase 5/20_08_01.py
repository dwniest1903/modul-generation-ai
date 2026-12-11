import asyncio
import json
from pathlib import Path
import sys
import httpx

BACKEND_DIR = Path(__file__).resolve().parent / "ai_backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.main import app


async def test_exercise_1_four_spans():
    print("=== Latihan 20.8 (No. 1): 4-Stage RAG Tracing (embedding -> retrieval -> reranking -> generation) ===\n")
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=60.0) as client:
            await client.post(
                "/v1/rag/index",
                json={
                    "collection_name": "ex20_1_col",
                    "documents": [
                        {
                            "text": "Sasando adalah alat musik petik tradisional dari Pulau Rote, Nusa Tenggara Timur yang terbuat dari daun lontar.",
                            "metadata": {"source": "ntt.txt"},
                        },
                        {
                            "text": "Angklung berasal dari Jawa Barat dan dimainkan dengan cara digoyangkan.",
                            "metadata": {"source": "jabar.txt"},
                        },
                    ],
                },
            )

            r_query = await client.post(
                "/v1/rag/query",
                json={
                    "query": "Dari mana asal alat musik Sasando dan terbuat dari bahan apa?",
                    "collection_name": "ex20_1_col",
                    "k": 2,
                },
            )
            data = r_query.json()
            trace_id = data["trace_id"]

            r_trace = await client.get(f"/v1/traces/{trace_id}")
            print("\n=== Ringkasan 4 Spans + Root Span ===")
            print(json.dumps(r_trace.json(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(test_exercise_1_four_spans())
