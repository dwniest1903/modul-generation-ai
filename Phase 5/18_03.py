import json
import urllib.error
import urllib.request
import chromadb
import streamlit as st

st.set_page_config(page_title="RAG Chat (Local Ollama)", page_icon="📚", layout="wide")
st.title("📚 Chat with Your Documents (Local Ollama)")

OLLAMA_BASE_URL = "http://localhost:11434"


# ── Vector Store (Cached per server process) ─────────────────────────────────
@st.cache_resource
def get_chroma_client():
    return chromadb.Client()


def get_vector_store():
    client = get_chroma_client()
    return client.get_or_create_collection(
        "uploaded_docs", metadata={"hnsw:space": "cosine"}
    )


collection = get_vector_store()


# ── Session state ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "doc_counter" not in st.session_state:
    st.session_state.doc_counter = 0


# ── Local Ollama Helpers (Embed & Stream Chat) ───────────────────────────────
def embed(texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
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
            return embed(texts, model="qwen2.5:1.5b")
        raise


def stream_ollama_rag(
    system_prompt: str,
    messages: list[dict],
    model: str = "qwen2.5:1.5b",
    temperature: float = 0.2,
    max_tokens: int = 512,
):
    payload_messages = [{"role": "system", "content": system_prompt}]
    payload_messages.extend(messages)

    body = {
        "model": model,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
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
        yield f"\n\n⚠️ **Gagal terhubung ke Ollama (`{OLLAMA_BASE_URL}`).** Pastikan Ollama aktif. Detail: `{e}`"


# ── Chunking & Indexing Helpers ──────────────────────────────────────────────
def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks, start = [], 0
    step = max(1, size - overlap)
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += step
    return chunks


def index_document(text: str, filename: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0
    embeddings = embed(chunks)
    doc_id = f"doc_{st.session_state.doc_counter}"
    st.session_state.doc_counter += 1

    collection.add(
        ids=[f"{doc_id}_chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[{"filename": filename, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)


def retrieve(query: str, k: int = 4) -> list[tuple[str, dict]]:
    total = collection.count()
    if total == 0:
        return []
    q_emb = embed([query])[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=min(k, total),
        include=["documents", "metadatas"],
    )
    return list(zip(results["documents"][0], results["metadatas"][0]))


# ── Sidebar: File Upload & Settings ──────────────────────────────────────────
with st.sidebar:
    st.header("Upload Documents")
    uploaded = st.file_uploader(
        "Upload .txt or .md files",
        type=["txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded:
        for file in uploaded:
            if file.name not in st.session_state.indexed_files:
                with st.spinner(f"Indexing {file.name}..."):
                    text = file.read().decode("utf-8", errors="ignore")
                    n = index_document(text, file.name)
                    st.session_state.indexed_files.append(file.name)
                    st.success(f"{file.name}: {n} chunks indexed")

    if st.session_state.indexed_files:
        st.subheader("Indexed files")
        for f in st.session_state.indexed_files:
            st.caption(f"✓ {f}")

    st.divider()
    k = st.slider("Chunks to retrieve", 1, 8, 4)
    show_src = st.checkbox("Show retrieved context", value=True)

    if st.button("Clear all", use_container_width=True):
        st.session_state.messages = []
        st.session_state.indexed_files = []
        st.session_state.doc_counter = 0
        try:
            get_chroma_client().delete_collection("uploaded_docs")
        except Exception:
            pass
        st.rerun()


# ── Main Chat Area ───────────────────────────────────────────────────────────
col_chat, col_context = st.columns([3, 1]) if show_src else (st, None)

with col_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input := st.chat_input("Ask about your documents..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Retrieve context
        retrieved_items = retrieve(user_input, k=k)
        chunks = [item[0] for item in retrieved_items]
        context = (
            "\n\n---\n\n".join(chunks)
            if chunks
            else "No documents indexed yet."
        )

        if show_src and col_context:
            with col_context:
                st.subheader("Retrieved context")
                if not retrieved_items:
                    st.caption("No chunks retrieved.")
                for i, (chunk, meta) in enumerate(retrieved_items, 1):
                    label = f"Chunk {i} ({meta.get('filename', 'doc')})"
                    with st.expander(label, expanded=(i == 1)):
                        st.caption(chunk[:350])

        system = f"""Answer the user's question using ONLY the context below.
If the context does not contain the answer, say so clearly.

Context:
{context}"""

        with st.chat_message("assistant"):
            reply = st.write_stream(
                stream_ollama_rag(
                    system_prompt=system,
                    messages=st.session_state.messages,
                    model="qwen2.5:1.5b",
                )
            )

        st.session_state.messages.append({"role": "assistant", "content": reply})