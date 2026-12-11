import streamlit as st

def render_messages(messages: list[dict]) -> None:
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

def init_session(key: str = "messages") -> None:
    if key not in st.session_state:
        st.session_state[key] = []
