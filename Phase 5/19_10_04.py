from pathlib import Path
import subprocess
import sys

BACKEND_DIR = Path(__file__).resolve().parent / "ai_backend"

if __name__ == "__main__":
    print("=== Latihan 19.10 (No. 4): Integration Test Streaming SSE (pytest) ===")
    subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_streaming_integration.py", "-v"],
        cwd=str(BACKEND_DIR),
    )
