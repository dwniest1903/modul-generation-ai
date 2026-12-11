import asyncio
import json
from pathlib import Path
import sys
import httpx

BACKEND_DIR = Path(__file__).resolve().parent / "ai_backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.main import app


async def test_request_tracing():
    print("=== Uji Hierarchical Request Tracing (Module 20.3) ===\n")
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=60.0) as client:
            # 1. Index dokumen ke ChromaDB
            await client.post(
                "/v1/rag/index",
                json={
                    "collection_name": "trace_col",
                    "documents": [
                        {
                            "text": "Kolintang adalah alat musik perkusi kayu tradisional dari Minahasa, Sulawesi Utara.",
                            "metadata": {"source": "sulut.txt"},
                        },
                        {
                            "text": "Talempong adalah alat musik pukul tradisional khas Minangkabau, Sumatera Barat.",
                            "metadata": {"source": "sumbar.txt"},
                        },
                    ],
                },
            )

            # 2. Kirim query RAG untuk menghasilkan trace_id & 3 hierarchical spans
            r_query = await client.post(
                "/v1/rag/query",
                json={
                    "query": "Dari daerah mana asal alat musik Kolintang?",
                    "collection_name": "trace_col",
                    "k": 2,
                },
            )
            rag_data = r_query.json()
            trace_id = rag_data["trace_id"]

            print(f"\n[RAG Response] Trace ID: {trace_id}")
            print(f"Jawaban: {rag_data['answer']}")

            # 3. Ambil seluruh rangkaian spans berdasarkan trace_id
            r_trace = await client.get(f"/v1/traces/{trace_id}")
            print("\n=== Rincian Spans (retrieve -> generate -> rag_request) ===")
            print(json.dumps(r_trace.json(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(test_request_tracing())
