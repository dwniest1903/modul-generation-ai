import asyncio
import json
import time
import urllib.error
import urllib.request
import streamlit as st

st.set_page_config(page_title="Ex 1: Model Comparison", page_icon="⚖️", layout="wide")
st.title("⚖️ Side-by-Side Model Comparison (Async Local Ollama)")

OLLAMA_BASE_URL = "http://localhost:11434"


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


def _sync_ollama_call(model: str, prompt: str, temperature: float) -> dict:
    start = time.perf_counter()
    body = {
        "model": model,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": 256},
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            elapsed = time.perf_counter() - start
            text = data.get("message", {}).get("content", "").strip()
            prompt_tokens = data.get("prompt_eval_count", len(prompt.split()))
            output_tokens = data.get("eval_count", len(text.split()))
            return {
                "ok": True,
                "text": text,
                "latency_s": round(elapsed, 2),
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "total_tokens": prompt_tokens + output_tokens,
            }
    except Exception as e:
        return {
            "ok": False,
            "text": f"Error: {e}",
            "latency_s": round(time.perf_counter() - start, 2),
            "prompt_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }


async def compare_models_async(
    prompt: str, m1: str, t1: float, m2: str, t2: float
) -> tuple[dict, dict]:
    res1, res2 = await asyncio.gather(
        asyncio.to_thread(_sync_ollama_call, m1, prompt, t1),
        asyncio.to_thread(_sync_ollama_call, m2, prompt, t2),
    )
    return res1, res2


models = get_local_models()
default_idx = models.index("qwen2.5:1.5b") if "qwen2.5:1.5b" in models else 0

col_cfg1, col_cfg2 = st.columns(2)
with col_cfg1:
    st.subheader("Model A")
    model_a = st.selectbox("Select Model A", models, index=default_idx, key="ma")
    temp_a = st.slider("Temperature A", 0.0, 1.0, 0.1, step=0.1, key="ta")

with col_cfg2:
    st.subheader("Model B")
    model_b = st.selectbox("Select Model B", models, index=default_idx, key="mb")
    temp_b = st.slider("Temperature B", 0.0, 1.0, 0.8, step=0.1, key="tb")

prompt = st.text_area(
    "Enter prompt to compare both models simultaneously:",
    value="Explain Reciprocal Rank Fusion (RRF) in 3 concise bullet points.",
    height=90,
)

if st.button("Compare Models", type="primary"):
    if prompt.strip():
        with st.spinner("Running both models concurrently via asyncio.gather..."):
            out_a, out_b = asyncio.run(
                compare_models_async(prompt, model_a, temp_a, model_b, temp_b)
            )

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.markdown(f"### 🅰️ {model_a} (temp={temp_a})")
            m1, m2 = st.columns(2)
            m1.metric("Latency", f"{out_a['latency_s']} s")
            m2.metric("Total Tokens", f"{out_a['total_tokens']}")
            st.info(out_a["text"])

        with res_col2:
            st.markdown(f"### 🅱️ {model_b} (temp={temp_b})")
            m3, m4 = st.columns(2)
            m3.metric("Latency", f"{out_b['latency_s']} s")
            m4.metric("Total Tokens", f"{out_b['total_tokens']}")
            st.info(out_b["text"])