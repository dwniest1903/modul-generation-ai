import json
import urllib.error
import urllib.request
import streamlit as st

st.set_page_config(page_title="AI Chat (Local Ollama)", page_icon="🤖", layout="centered")
st.title("AI Chat (Local Ollama)")

OLLAMA_BASE_URL = "http://localhost:11434"


# ── Helper: Ambil daftar model lokal dari Ollama (cached) ─────────────────────
@st.cache_data(ttl=30)
def get_local_models() -> list[str]:
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m["name"] for m in data.get("models", [])]
            return models if models else ["qwen2.5:1.5b"]
    except Exception:
        return ["qwen2.5:1.5b"]


# ── Helper: Streaming generator dari Ollama /api/chat ────────────────────────
def stream_ollama_chat(
    model: str,
    system_prompt: str,
    messages: list[dict],
    temperature: float,
    max_tokens: int,
):
    payload_messages = []
    if system_prompt.strip():
        payload_messages.append({"role": "system", "content": system_prompt.strip()})
    payload_messages.extend(messages)

    body = {
        "model": model,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_predict": int(max_tokens),
        },
        "messages": payload_messages,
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
        yield f"\n\n⚠️ **Gagal terhubung ke Ollama (`{OLLAMA_BASE_URL}`).** Pastikan aplikasi Ollama sudah berjalan. Detail: `{e}`"


# ── Session state initialisation ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": str, "content": str}


# ── Sidebar settings ─────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    available_models = get_local_models()
    default_idx = (
        available_models.index("qwen2.5:1.5b")
        if "qwen2.5:1.5b" in available_models
        else 0
    )

    model = st.selectbox("Model (Ollama)", available_models, index=default_idx)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05)
    max_tokens = st.number_input(
        "Max tokens", min_value=64, max_value=4096, value=512, step=64
    )
    system_prompt = st.text_area(
        "System prompt",
        value="You are a helpful and concise AI assistant.",
        height=100,
    )
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Render existing messages ─────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ── Handle new user input ────────────────────────────────────────────────────
if user_input := st.chat_input("Type a message..."):
    # Add and display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Stream assistant response
    with st.chat_message("assistant"):
        response_text = st.write_stream(
            stream_ollama_chat(
                model=model,
                system_prompt=system_prompt,
                messages=st.session_state.messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )

    st.session_state.messages.append({"role": "assistant", "content": response_text})