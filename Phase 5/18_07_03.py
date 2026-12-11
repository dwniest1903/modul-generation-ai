import base64
import json
import urllib.error
import urllib.request
import streamlit as st

st.set_page_config(page_title="Ex 3: Image Q&A", page_icon="🖼️", layout="centered")
st.title("🖼️ Image Q&A App (Base64 + Streaming)")

OLLAMA_BASE_URL = "http://localhost:11434"


@st.cache_data(ttl=30)
def detect_vision_model() -> tuple[str, bool]:
    """Cek apakah ada model vision lokal di Ollama (seperti llava, moondream, minicpm-v)."""
    vision_keywords = ("llava", "vision", "moondream", "minicpm-v", "bakllava")
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            models = [m["name"] for m in json.loads(resp.read().decode("utf-8")).get("models", [])]
            for m in models:
                if any(k in m.lower() for k in vision_keywords):
                    return m, True
            return (models[0] if models else "qwen2.5:1.5b"), False
    except Exception:
        return "qwen2.5:1.5b", False


def stream_image_qa(model: str, question: str, image_b64: str):
    body = {
        "model": model,
        "stream": True,
        "options": {"temperature": 0.2, "num_predict": 300},
        "messages": [
            {
                "role": "user",
                "content": question,
                "images": [image_b64],
            }
        ],
    }
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            for line in resp:
                if not line:
                    continue
                chunk = json.loads(line.decode("utf-8"))
                token = chunk.get("message", {}).get("content", "")
                if token:
                    yield token
                if chunk.get("done"):
                    break
    except urllib.error.HTTPError as e:
        err_msg = e.read().decode("utf-8", errors="ignore")
        yield (
            f"\n\n⚠️ Model `{model}` menolak input gambar (`HTTP {e.code}`). "
            f"Jalankan `ollama pull moondream` atau `ollama pull llava` di terminal jika ingin menguji vision model secara lokal.\n\nDetail: `{err_msg}`"
        )
    except urllib.error.URLError as e:
        yield f"\n\n⚠️ Gagal terhubung ke Ollama: `{e}`"


selected_model, has_vision = detect_vision_model()

if has_vision:
    st.success(f"Vision model terdeteksi: **{selected_model}**")
else:
    st.warning(
        f"Belum ada model vision lokal (seperti `moondream` / `llava`). "
        f"Saat ini terdeteksi `{selected_model}` (text-only). Gambar tetap akan di-encode ke Base64."
    )

uploaded_img = st.file_uploader("Upload an image (PNG / JPG)", type=["png", "jpg", "jpeg"])

if uploaded_img is not None:
    st.image(uploaded_img, caption=uploaded_img.name, use_container_width=True)
    img_bytes = uploaded_img.getvalue()
    img_b64 = base64.b64encode(img_bytes).decode("utf-8")
    st.caption(f"Base64 encoded payload size: {len(img_b64):,} characters")

    question = st.text_input(
        "Ask a question about this image:",
        value="Describe what you see in this image in detail.",
    )

    if st.button("Analyze Image", type="primary"):
        with st.chat_message("assistant"):
            st.write_stream(stream_image_qa(selected_model, question, img_b64))