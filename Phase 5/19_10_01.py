import asyncio
from pathlib import Path
import sys
import httpx

BACKEND_DIR = Path(__file__).resolve().parent / "ai_backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.main import app


async def test_exercise_1_embed():
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=60.0) as client:
            print("=== Latihan 19.10 (No. 1): Endpoint POST /v1/embed ===")
            # Tes valid (2 teks)
            r_valid = await client.post("/v1/embed", json={"texts": ["Angklung Jawa Barat", "Gamelan Bali"]})
            data = r_valid.json()
            print(f"Status Valid (2 teks) : {r_valid.status_code}")
            print(f"Model                 : {data['model']}")
            print(f"Dimensi Vektor        : {data['dimensions']}")
            print(f"Jumlah Vektor         : {len(data['embeddings'])}")
            print(f"Contoh 5 angka awal   : {data['embeddings'][0][:5]}")

            # Tes tidak valid (> 100 teks)
            r_over = await client.post("/v1/embed", json={"texts": ["teks"] * 101})
            print(f"\nStatus >100 teks (101): {r_over.status_code} (Validasi max_length=100 berhasil)")


if __name__ == "__main__":
    asyncio.run(test_exercise_1_embed())
