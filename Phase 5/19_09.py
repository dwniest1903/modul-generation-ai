import asyncio
import json
from pathlib import Path
import subprocess
import sys
import httpx

BACKEND_DIR = Path(__file__).resolve().parent / "ai_backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.main import app


def run_pytest_suite():
    print("=== 1. Menjalankan Automated Unit Tests (pytest tests/ -v) ===")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v"],
        cwd=str(BACKEND_DIR),
    )
    return result.returncode


async def test_streaming_endpoint():
    print("\n=== 2. Menguji SSE Streaming Endpoint (/v1/chat/stream) ===")
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=60.0) as client:
            payload = {
                "messages": [{"role": "user", "content": "Sebutkan angka 1 sampai 5 secara singkat."}],
                "model": "qwen2.5:1.5b",
                "stream": True,
                "max_tokens": 40,
            }
            async with client.stream(
                "POST",
                "/v1/chat/stream",
                headers={"X-API-Key": "dev-key-123"},
                json=payload,
            ) as resp:
                print("Status Streaming:", resp.status_code)
                print("Output Stream: ", end="", flush=True)
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        event = json.loads(line[6:])
                        if event["type"] == "token":
                            print(event["content"], end="", flush=True)
                        elif event["type"] == "done":
                            print(f"\n[Selesai | Input Tokens: {event['input_tokens']}, Output Tokens: {event['output_tokens']}]")


if __name__ == "__main__":
    run_pytest_suite()
    asyncio.run(test_streaming_endpoint())
