import json
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent / "ai_backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.utils.judge import RAGEvalCase, run_eval_suite


if __name__ == "__main__":
    print("=== Uji LLM-as-Judge Evaluation Suite (Module 20.4 - Local Ollama) ===\n")

    test_cases = [
        # Kasus 1: Jawaban setia pada konteks (Faithful & Bebas Halusinasi)
        RAGEvalCase(
            question="Dari mana asal alat musik Angklung dan terbuat dari apa?",
            context="Angklung adalah alat musik tradisional masyarakat Sunda di Jawa Barat yang dibuat dari tabung-tabung bambu.",
            answer="Angklung berasal dari Jawa Barat dan terbuat dari tabung-tabung bambu.",
            ground_truth="Angklung berasal dari Jawa Barat dan terbuat dari bambu.",
        ),
        # Kasus 2: Jawaban mengarang fakta di luar konteks (Halusinasi)
        RAGEvalCase(
            question="Dari mana asal alat musik Sape?",
            context="Sape adalah alat musik petik tradisional suku Dayak di Kalimantan.",
            answer="Sape berasal dari Bali dan dimainkan dengan cara ditiup saat upacara panen raya di Jepang.",
            ground_truth="Sape adalah alat musik petik tradisional suku Dayak dari Kalimantan.",
        ),
    ]

    report = run_eval_suite(test_cases)
    print(json.dumps(report, indent=2, ensure_ascii=False))
