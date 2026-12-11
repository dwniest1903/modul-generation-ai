import asyncio
import json
import httpx


async def test_sse_stream():
    url = "http://127.0.0.1:8000/v1/chat/stream"
    headers = {"X-API-Key": "dev-key-123", "Content-Type": "application/json"}
    payload = {
        "messages": [{"role": "user", "content": "Sebutkan 3 alat musik tradisional Indonesia secara singkat."}],
        "model": "qwen2.5:1.5b",
        "temperature": 0.3,
        "stream": True,
    }

    print("=== Menguji SSE Streaming (/v1/chat/stream) ===")
    async with httpx.AsyncClient(timeout=60.0) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                print("Error HTTP:", resp.status_code, await resp.aread())
                return

            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    data = json.loads(line[6:])
                    if data["type"] == "token":
                        print(data["content"], end="", flush=True)
                    elif data["type"] == "done":
                        print(f"\n\n[Selesai | Input tokens: {data['input_tokens']} | Output tokens: {data['output_tokens']}]")
                    elif data["type"] == "error":
                        print("\n[Stream Error]:", data["detail"])


if __name__ == "__main__":
    asyncio.run(test_sse_stream())
