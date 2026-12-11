import asyncio
import json
import httpx

async def test_pydantic_validation():
    url = "http://127.0.0.1:8000/v1/chat"
    headers = {"X-API-Key": "dev-key-123"}
    async with httpx.AsyncClient(timeout=60.0) as client:
        print("=== 1. Request Valid (HTTP 200) ===")
        r1 = await client.post(url, headers=headers, json={
            "messages": [{"role": "user", "content": "Sebutkan 1 alat musik dari Jawa Barat."}],
            "model": "qwen2.5:1.5b",
            "temperature": 0.7,
            "max_tokens": 50,
            "session_id": "sesi_19_04"
        })
        print("Status:", r1.status_code)
        print(json.dumps(r1.json(), indent=2, ensure_ascii=False))

        print("\n=== 2. Request Tidak Valid: temperature=5.0 (HTTP 422) ===")
        r2 = await client.post(url, headers=headers, json={
            "messages": [{"role": "user", "content": "Halo"}],
            "temperature": 5.0
        })
        print("Status:", r2.status_code)
        print(json.dumps(r2.json(), indent=2, ensure_ascii=False))

        print("\n=== 3. Request Tidak Valid: messages kosong (HTTP 422) ===")
        r3 = await client.post(url, headers=headers, json={"messages": []})
        print("Status:", r3.status_code)
        print(json.dumps(r3.json(), indent=2, ensure_ascii=False))

if __name__ == "__main__":
    asyncio.run(test_pydantic_validation())
