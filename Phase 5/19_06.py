import asyncio
import json
import httpx


async def test_rag_endpoints():
    base_url = "http://127.0.0.1:8000/v1"
    async with httpx.AsyncClient(timeout=60.0) as client:
        # 1. Batch index dokumen ke collection 'musik_nusantara'
        print("=== 1. Mengindeks Dokumen ke /v1/rag/index ===")
        index_payload = {
            "collection_name": "musik_nusantara",
            "documents": [
                {
                    "text": "Angklung adalah alat musik multitonal tradisional dari Jawa Barat yang terbuat dari bambu dan dibunyikan dengan cara digoyangkan.",
                    "metadata": {"source": "ensiklopedia_jabar.pdf", "daerah": "Jawa Barat"},
                },
                {
                    "text": "Sasando adalah alat musik petik tradisional dari Pulau Rote, Nusa Tenggara Timur, dengan wadah resonansi dari daun lontar.",
                    "metadata": {"source": "ensiklopedia_ntt.pdf", "daerah": "NTT"},
                },
                {
                    "text": "Kolintang adalah alat musik perkusi kayu tradisional dari Minahasa, Sulawesi Utara, yang dimainkan dengan stik pemukul.",
                    "metadata": {"source": "ensiklopedia_sulut.pdf", "daerah": "Sulawesi Utara"},
                },
            ],
        }
        r_idx = await client.post(f"{base_url}/rag/index", json=index_payload)
        print("Status Index:", r_idx.status_code, r_idx.json())

        # 2. Query RAG dengan filter metadata opsional
        print("\n=== 2. Bertanya ke /v1/rag/query ===")
        query_payload = {
            "query": "Alat musik apa yang terbuat dari daun lontar dan berasal dari mana?",
            "collection_name": "musik_nusantara",
            "k": 2,
            "model": "qwen2.5:1.5b",
        }
        r_qry = await client.post(f"{base_url}/rag/query", json=query_payload)
        print("Status Query:", r_qry.status_code)
        print(json.dumps(r_qry.json(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(test_rag_endpoints())
import asyncio
import json
import httpx


async def test_rag_endpoints():
    base_url = "http://127.0.0.1:8000/v1"
    async with httpx.AsyncClient(timeout=60.0) as client:
        # 1. Batch index dokumen ke collection 'musik_nusantara'
        print("=== 1. Mengindeks Dokumen ke /v1/rag/index ===")
        index_payload = {
            "collection_name": "musik_nusantara",
            "documents": [
                {
                    "text": "Angklung adalah alat musik multitonal tradisional dari Jawa Barat yang terbuat dari bambu dan dibunyikan dengan cara digoyangkan.",
                    "metadata": {"source": "ensiklopedia_jabar.pdf", "daerah": "Jawa Barat"},
                },
                {
                    "text": "Sasando adalah alat musik petik tradisional dari Pulau Rote, Nusa Tenggara Timur, dengan wadah resonansi dari daun lontar.",
                    "metadata": {"source": "ensiklopedia_ntt.pdf", "daerah": "NTT"},
                },
                {
                    "text": "Kolintang adalah alat musik perkusi kayu tradisional dari Minahasa, Sulawesi Utara, yang dimainkan dengan stik pemukul.",
                    "metadata": {"source": "ensiklopedia_sulut.pdf", "daerah": "Sulawesi Utara"},
                },
            ],
        }
        r_idx = await client.post(f"{base_url}/rag/index", json=index_payload)
        print("Status Index:", r_idx.status_code, r_idx.json())

        # 2. Query RAG dengan filter metadata opsional
        print("\n=== 2. Bertanya ke /v1/rag/query ===")
        query_payload = {
            "query": "Alat musik apa yang terbuat dari daun lontar dan berasal dari mana?",
            "collection_name": "musik_nusantara",
            "k": 2,
            "model": "qwen2.5:1.5b",
        }
        r_qry = await client.post(f"{base_url}/rag/query", json=query_payload)
        print("Status Query:", r_qry.status_code)
        print(json.dumps(r_qry.json(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(test_rag_endpoints())