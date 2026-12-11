import httpx
from src.config import settings


async def check_ollama_health() -> bool:
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            return resp.status_code == 200
    except Exception:
        return False


async def generate_chat_with_usage(
    messages: list[dict],
    model: str = "qwen2.5:1.5b",
    temperature: float = 0.7,
    max_tokens: int = 1024,
    system_prompt: str | None = None,
) -> dict:
    payload_msgs = []
    if system_prompt:
        payload_msgs.append({"role": "system", "content": system_prompt})
    payload_msgs.extend(messages)

    payload = {
        "model": model,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
        "messages": payload_msgs,
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(f"{settings.ollama_base_url}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        text = data["message"]["content"].strip()
        in_tok = data.get("prompt_eval_count", sum(len(m["content"].split()) for m in payload_msgs))
        out_tok = data.get("eval_count", len(text.split()))
        return {
            "text": text,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        }


async def embed_texts(texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{settings.ollama_base_url}/api/embed",
            json={"model": model, "input": texts},
        )
        if resp.status_code == 404:
            resp = await client.post(
                f"{settings.ollama_base_url}/api/embed",
                json={"model": settings.default_chat_model, "input": texts},
            )
        resp.raise_for_status()
        return resp.json()["embeddings"]
