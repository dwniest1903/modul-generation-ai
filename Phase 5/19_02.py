import asyncio
import httpx


async def test_fastapi_openapi_19_02():
    base_url = "http://127.0.0.1:8000"

    async with httpx.AsyncClient(timeout=30.0) as client:
        # 1. Cek Dokumentasi Interaktif Swagger UI (/docs)
        print("=== 1. Cek Swagger UI (/docs) ===")
        r_docs = await client.get(f"{base_url}/docs")
        print("Status /docs:", r_docs.status_code, "| Content-Type:", r_docs.headers.get("content-type"))

        # 2. Cek Dokumentasi Redoc (/redoc)
        print("\n=== 2. Cek Redoc (/redoc) ===")
        r_redoc = await client.get(f"{base_url}/redoc")
        print("Status /redoc:", r_redoc.status_code)

        # 3. Cek Spesifikasi Auto-Generated OpenAPI JSON (/openapi.json)
        print("\n=== 3. Cek OpenAPI Schema (/openapi.json) ===")
        r_spec = await client.get(f"{base_url}/openapi.json")
        spec = r_spec.json()
        print("Status /openapi.json:", r_spec.status_code)
        print("Judul API:", spec.get("info", {}).get("title"))
        print("Versi API:", spec.get("info", {}).get("version"))
        print("Daftar Endpoint Terdaftar:")
        for path, methods in spec.get("paths", {}).items():
            print(f"  - {list(methods.keys())[0].upper():6s} {path}")


if __name__ == "__main__":
    asyncio.run(test_fastapi_openapi_19_02())
