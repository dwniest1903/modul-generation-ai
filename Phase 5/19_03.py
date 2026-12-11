import asyncio
import json
import httpx


async def test_app_architecture_19_03():
    base_url = "http://127.0.0.1:8000"

    async with httpx.AsyncClient(timeout=30.0) as client:
        # 1. Uji Endpoint /health & Timing Middleware (X-Response-Time-Ms)
        print("=== 1. Cek Health & Middleware Waktu Respons (19.3) ===")
        r_health = await client.get(f"{base_url}/health")
        print("Status:", r_health.status_code)
        print("Header X-Response-Time-Ms:", r_health.headers.get("X-Response-Time-Ms"))
        print("Body:", json.dumps(r_health.json(), indent=2))

        # 2. Uji Header CORS (Preflight / Origin)
        print("\n=== 2. Cek Konfigurasi CORS ===")
        r_cors = await client.options(
            f"{base_url}/health",
            headers={
                "Origin": "http://localhost:8501",
                "Access-Control-Request-Method": "GET",
            },
        )
        print("Status CORS:", r_cors.status_code)
        print("Allow-Origin:", r_cors.headers.get("access-control-allow-origin"))

        # 3. Uji Endpoint Tidak Ditemukan (404 JSON)
        print("\n=== 3. Cek Routing Tidak Valid (404) ===")
        r_404 = await client.get(f"{base_url}/v1/tidak-ada")
        print("Status:", r_404.status_code, "| Body:", r_404.json())


if __name__ == "__main__":
    asyncio.run(test_app_architecture_19_03())
