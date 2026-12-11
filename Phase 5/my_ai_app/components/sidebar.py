import streamlit as st
from utils.clients import get_available_models


def render_model_sidebar(session_key: str = "messages") -> tuple[str, float, int]:
    with st.sidebar:
        st.header("Model Settings")
        models = get_available_models()
        default_idx = models.index("qwen2.5:1.5b") if "qwen2.5:1.5b" in models else 0
        model = st.selectbox("Ollama Model", models, index=default_idx)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.5, step=0.05)
        max_tokens = st.number_input("Max Tokens", 64, 2048, 512, step=64)

        if st.button("Clear Chat History", use_container_width=True):
            st.session_state[session_key] = []
            st.rerun()

    return model, temperature, int(max_tokens)