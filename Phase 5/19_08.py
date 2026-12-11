import asyncio
import json
import httpx


async def test_health_and_metrics():
    base_url = "http://127.0.0.1:8000"
    headers = {"X-API-Key": "dev-key-123"}

    async with httpx.AsyncClient(timeout=60.0) as client:
        print("=== 1. Cek GET /health (Dependency Check ke Ollama) ===")
        r_health = await client.get(f"{base_url}/health")
        print("Status:", r_health.status_code)
        print(json.dumps(r_health.json(), indent=2))

        print("\n=== 2. Kirim 1 Chat Valid + 1 Request Error (401) untuk memicu Metrik ===")
        await client.post(
            f"{base_url}/v1/chat",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "Sebutkan 1 alat musik dari Papua."}],
                "model": "qwen2.5:1.5b",
                "max_tokens": 30,
            },
        )
        # Simulasi error 401 (API key salah)
        await client.post(
            f"{base_url}/v1/chat",
            headers={"X-API-Key": "salah-key"},
            json={"messages": [{"role": "user", "content": "Tes"}]},
        )

        print("\n=== 3. Cek GET /metrics (Observability) ===")
        r_metrics = await client.get(f"{base_url}/metrics")
        print("Status:", r_metrics.status_code)
        print(json.dumps(r_metrics.json(), indent=2))


if __name__ == "__main__":
    asyncio.run(test_health_and_metrics())
