import json
import urllib.error
import urllib.request
import streamlit as st

OLLAMA_BASE_URL = "http://localhost:11434"


@st.cache_data(ttl=30)
def get_available_models() -> list[str]:
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m["name"] for m in data.get("models", [])]
            return models if models else ["qwen2.5:1.5b"]
    except Exception:
        return ["qwen2.5:1.5b"]


def embed_texts(texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))["embeddings"]
    except urllib.error.HTTPError as e:
        if e.code == 404 and model != "qwen2.5:1.5b":
            return embed_texts(texts, model="qwen2.5:1.5b")
        raise


def stream_chat(
    messages: list[dict],
    system_prompt: str = "",
    model: str = "qwen2.5:1.5b",
    temperature: float = 0.5,
    max_tokens: int = 512,
):
    payload_msgs = []
    if system_prompt.strip():
        payload_msgs.append({"role": "system", "content": system_prompt.strip()})
    payload_msgs.extend(messages)

    body = {
        "model": model,
        "stream": True,
        "options": {"temperature": temperature, "num_predict": int(max_tokens)},
        "messages": payload_msgs,
    }
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            for raw_line in resp:
                if not raw_line:
                    continue
                chunk = json.loads(raw_line.decode("utf-8"))
                token = chunk.get("message", {}).get("content", "")
                if token:
                    yield token
                if chunk.get("done", False):
                    break
    except urllib.error.URLError as e:
        yield f"\n\n⚠️ Ollama tidak terhubung: `{e}`"


def generate_once(
    prompt: str,
    system_prompt: str = "",
    model: str = "qwen2.5:1.5b",
    json_mode: bool = False,
) -> str:
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": prompt})

    body: dict = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 200},
        "messages": msgs,
    }
    if json_mode:
        body["format"] = "json"

    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))["message"]["content"].strip()