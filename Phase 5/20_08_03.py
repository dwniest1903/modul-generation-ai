import asyncio
import json
from pathlib import Path
import sys
import httpx

BACKEND_DIR = Path(__file__).resolve().parent / "ai_backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.main import app
from src.utils.observability_store import hallucination_monitor


async def test_exercise_3_hallucination_monitor():
    print("=== Latihan 20.8 (No. 3): HallucinationMonitor & GET /monitoring/hallucination-rate ===\n")

    # (a, b, c) Simulasi sampling produksi: 1 jawaban akurat & 1 jawaban berhalusinasi disimpan ke SQLite
    sample_1 = hallucination_monitor.maybe_evaluate(
        question="Dari mana asal Kolintang?",
        answer="Kolintang berasal dari Minahasa, Sulawesi Utara.",
        context="Kolintang adalah alat musik perkusi kayu tradisional dari Minahasa, Sulawesi Utara.",
        session_id="mon_sess_1",
        force=True,
    )
    print("Sampel 1 (Akurat)    :", json.dumps(sample_1, ensure_ascii=False))

    sample_2 = hallucination_monitor.maybe_evaluate(
        question="Dari mana asal Kolintang?",
        answer="Kolintang berasal dari Eropa dan dimainkan dengan cara digesek seperti biola.",
        context="Kolintang adalah alat musik perkusi kayu tradisional dari Minahasa, Sulawesi Utara.",
        session_id="mon_sess_2",
        force=True,
    )
    print("Sampel 2 (Halusinasi):", json.dumps(sample_2, ensure_ascii=False))

    # (d) Panggil endpoint GET /monitoring/hallucination-rate
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.get("/monitoring/hallucination-rate")
            print("\n=== Hasil GET /monitoring/hallucination-rate (7-Day Rolling Rate) ===")
            print("Status:", resp.status_code)
            print(json.dumps(resp.json(), indent=2))


if __name__ == "__main__":
    asyncio.run(test_exercise_3_hallucination_monitor())
