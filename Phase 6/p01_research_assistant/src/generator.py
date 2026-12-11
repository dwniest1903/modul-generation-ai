import json
import os
from typing import Generator
from dotenv import load_dotenv
import httpx
from src.retriever import RetrievedChunk

load_dotenv()

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

SYSTEM_PROMPT = """You are a research assistant. Answer the user's question using ONLY
the provided source excerpts. Every factual claim must be followed by a citation in the
format [Source N] corresponding to the numbered sources below.
Rules:
- Only use information from the provided sources.
- Always write citations exactly like [Source 1], [Source 2], etc.
- If the sources don't contain the answer, say: "I don't have enough information to answer that from the provided documents."
- Never fabricate citations or facts.
- Be thorough but concise."""


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered sources for the prompt."""
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        header = f"[Source {i}] {chunk.source}"
        if chunk.page:
            header += f", page {chunk.page}"
        parts.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(parts)


def stream_answer(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict],
    model: str = "qwen2.5:1.5b",
    max_tokens: int = 1536,
    temperature: float = 0.3,
) -> Generator[str, None, None]:
    """Stream the local Ollama LLM answer token by token."""
    context = build_context(chunks)
    user_content = f"Sources:\n{context}\n\n---\n\nQuestion: {question}"

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_content})

    payload = {
        "model": model,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
        "messages": messages,
    }

    with httpx.Client(timeout=120.0) as client:
        with client.stream("POST", f"{OLLAMA_BASE_URL}/api/chat", json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                token = data.get("message", {}).get("content", "")
                if token:
                    yield token
                if data.get("done"):
                    break
