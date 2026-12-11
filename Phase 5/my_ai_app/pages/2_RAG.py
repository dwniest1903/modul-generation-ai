import streamlit as st
from components.chat import init_session, render_messages
from components.sidebar import render_model_sidebar
from utils.clients import stream_chat
from utils.rag import add_document, get_chroma_client, search_docs

st.set_page_config(page_title="RAG", page_icon="📚", layout="wide")
st.title("📚 Document RAG Assistant")

init_session("rag_messages")
if "rag_files" not in st.session_state:
    st.session_state.rag_files = []

model, temp, max_tok = render_model_sidebar("rag_messages")

with st.sidebar:
    st.divider()
    st.subheader("Knowledge Base")
    files = st.file_uploader("Upload .txt / .md", type=["txt", "md"], accept_multiple_files=True)
    if files:
        for f in files:
            if f.name not in st.session_state.rag_files:
                text = f.read().decode("utf-8", errors="ignore")
                count = add_document(text, f.name, f"doc_{len(st.session_state.rag_files)}")
                st.session_state.rag_files.append(f.name)
                st.success(f"Indexed {f.name} ({count} chunks)")

    if st.button("Reset Vector DB", use_container_width=True):
        st.session_state.rag_files = []
        try:
            get_chroma_client().delete_collection("multipage_rag")
        except Exception:
            pass
        st.rerun()

render_messages(st.session_state.rag_messages)

if prompt := st.chat_input("Ask about uploaded documents..."):
    st.session_state.rag_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    hits = search_docs(prompt, k=3)
    context = "\n\n---\n\n".join(h[0] for h in hits) if hits else "No documents indexed."
    sys_prompt = f"Answer using ONLY the context below.\n\nContext:\n{context}"

    with st.chat_message("assistant"):
        reply = st.write_stream(
            stream_chat(
                messages=st.session_state.rag_messages,
                system_prompt=sys_prompt,
                model=model,
                temperature=temp,
                max_tokens=max_tok,
            )
        )
    st.session_state.rag_messages.append({"role": "assistant", "content": reply})