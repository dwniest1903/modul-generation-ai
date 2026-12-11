from datetime import datetime
import json
import urllib.error
import urllib.request
import streamlit as st

st.set_page_config(page_title="Ex 2: Chat + JSON Export", page_icon="💾", layout="centered")
st.title("💾 Chat App with JSON Conversation Export")

OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "qwen2.5:1.5b"

if "messages" not in st.session_state:
    st.session_state.messages = []


def stream_ollama(messages: list[dict], system_prompt: str, temperature: float):
    payload_msgs = [{"role": "system", "content": system_prompt}] + messages
    body = {
        "model": MODEL_NAME,
        "stream": True,
        "options": {"temperature": temperature, "num_predict": 512},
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
            for line in resp:
                if not line:
                    continue
                data = json.loads(line.decode("utf-8"))
                token = data.get("message", {}).get("content", "")
                if token:
                    yield token
                if data.get("done"):
                    break
    except urllib.error.URLError as e:
        yield f"\n\n⚠️ Ollama error: {e}"


with st.sidebar:
    st.header("Settings & Export")
    temp = st.slider("Temperature", 0.0, 1.0, 0.5, step=0.05)
    sys_prompt = st.text_area(
        "System Prompt", value="You are a helpful AI assistant.", height=80
    )

    st.divider()
    st.subheader("Export Conversation")
    export_payload = json.dumps(
        {
            "exported_at": datetime.now().isoformat(),
            "model": MODEL_NAME,
            "message_count": len(st.session_state.messages),
            "messages": st.session_state.messages,
        },
        indent=2,
        ensure_ascii=False,
    )

    st.download_button(
        label="⬇️ Download Chat (.json)",
        data=export_payload,
        file_name=f"chat_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
        disabled=len(st.session_state.messages) == 0,
        use_container_width=True,
    )

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Type a message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        reply = st.write_stream(
            stream_ollama(st.session_state.messages, sys_prompt, temp)
        )
    st.session_state.messages.append({"role": "assistant", "content": reply})