import asyncio
from pathlib import Path
import sys
import httpx

BACKEND_DIR = Path(__file__).resolve().parent / "ai_backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.main import app
from src.utils.regression import RegressionSuite, run_regression_check


async def build_rag_responses(questions: list[str]) -> dict[str, dict]:
    """Jalankan pipeline RAG lokal FastAPI untuk mengumpulkan jawaban & sumber."""
    responses: dict[str, dict] = {}
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=60.0) as client:
            await client.post(
                "/v1/rag/index",
                json={
                    "collection_name": "reg_col",
                    "documents": [
                        {
                            "text": "Angklung adalah alat musik tradisional bambu dari Jawa Barat yang dimainkan dengan cara digoyangkan.",
                            "metadata": {"source": "jabar.txt"},
                        },
                        {
                            "text": "Gamelan Bali memiliki tempo yang dinamis dan digunakan dalam upacara adat maupun pertunjukan seni di Bali.",
                            "metadata": {"source": "bali.txt"},
                        },
                    ],
                },
            )
            for q in questions:
                r = await client.post(
                    "/v1/rag/query",
                    json={"query": q, "collection_name": "reg_col", "k": 1},
                )
                responses[q] = r.json()
    return responses


if __name__ == "__main__":
    print("=== Uji Automated Regression Testing (Module 20.5 - Local Ollama) ===\n")

    test_cases = [
        {
            "question": "Bagaimana cara memainkan Angklung dan dari mana asalnya?",
            "context": "Angklung adalah alat musik tradisional bambu dari Jawa Barat yang dimainkan dengan cara digoyangkan.",
            "ground_truth": "Angklung berasal dari Jawa Barat dan dimainkan dengan cara digoyangkan.",
        },
        {
            "question": "Bagaimana karakteristik Gamelan Bali?",
            "context": "Gamelan Bali memiliki tempo yang dinamis dan digunakan dalam upacara adat maupun pertunjukan seni di Bali.",
            "ground_truth": "Gamelan Bali memiliki tempo yang dinamis.",
        },
    ]

    # Jalankan pipeline RAG nyata sekali untuk mendapatkan output terkini
    rag_outputs = asyncio.run(build_rag_responses([tc["question"] for tc in test_cases]))

    baseline_file = BACKEND_DIR / "baselines" / "eval_baseline.json"
    if baseline_file.exists():
        baseline_file.unlink()  # Reset agar demo mulai bersih

    suite = RegressionSuite(baseline_path=str(baseline_file))

    print("--- Tahap 1: Jalankan pertama kali untuk menyimpan Baseline ---")
    passed_1, _ = run_regression_check(lambda q: rag_outputs[q], test_cases, suite)
    print("Hasil Tahap 1 (Passed):", passed_1)

    print("\n--- Tahap 2: Jalankan ulang dengan kualitas sama (Harus Lolos / No Regressions) ---")
    passed_2, _ = run_regression_check(lambda q: rag_outputs[q], test_cases, suite)
    print("Hasil Tahap 2 (Passed):", passed_2)

    print("\n--- Tahap 3: Simulasi Perubahan Prompt Buruk / Halusinasi (Harus Terdeteksi Regresi) ---")
    degraded_pipeline = lambda q: {
        "answer": "Maaf, saya tidak tahu apa-apa dan alat musik itu berasal dari planet Mars.",
        "sources": rag_outputs[q].get("sources", []),
    }
    passed_3, _ = run_regression_check(degraded_pipeline, test_cases, suite)
    print("Hasil Tahap 3 (Passed):", passed_3)
