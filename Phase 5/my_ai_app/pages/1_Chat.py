import streamlit as st
from components.chat import init_session, render_messages
from components.sidebar import render_model_sidebar
from utils.clients import stream_chat

st.set_page_config(page_title="Chat", page_icon="💬")
st.title("💬 General AI Chat")

init_session("chat_messages")
model, temp, max_tok = render_model_sidebar("chat_messages")

render_messages(st.session_state.chat_messages)

if prompt := st.chat_input("Ask anything..."):
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        reply = st.write_stream(
            stream_chat(
                messages=st.session_state.chat_messages,
                system_prompt="You are a helpful and concise AI assistant.",
                model=model,
                temperature=temp,
                max_tokens=max_tok,
            )
        )
    st.session_state.chat_messages.append({"role": "assistant", "content": reply})