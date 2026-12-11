import asyncio
from pathlib import Path
import sqlite3
import httpx


async def test_background_and_rate_limit():
    url = "http://127.0.0.1:8000/v1/chat"
    headers = {"X-API-Key": "dev-key-123"}
    payload = {
        "messages": [{"role": "user", "content": "Jawab 1 kata saja: Halo?"}],
        "model": "qwen2.5:1.5b",
        "max_tokens": 10,
        "session_id": "test_19_07",
    }

    print("=== 1. Menguji Rate Limiter (Batas 5 req/menit) ===")
    async with httpx.AsyncClient(timeout=60.0) as client:
        for i in range(1, 7):
            resp = await client.post(url, headers=headers, json=payload)
            print(f"Request #{i} -> Status: {resp.status_code}")
            if resp.status_code == 429:
                print("   [Terblokir Rate Limit]:", resp.json())
                print("   [Header Retry-After]:", resp.headers.get("Retry-After"), "detik")

    print("\n=== 2. Mengecek Log SQLite Background Task ===")
    db_path = Path(__file__).parent / "ai_backend" / "interactions.db"
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        rows = conn.execute("SELECT session_id, query, tokens, latency_ms FROM logs ORDER BY ts DESC LIMIT 3").fetchall()
        conn.close()
        for r in rows:
            print("  Log tercatat:", r)
    else:
        print("  File interactions.db belum ditemukan.")


if __name__ == "__main__":
    asyncio.run(test_background_and_rate_limit())
