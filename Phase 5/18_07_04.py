import json
import time
import urllib.error
import urllib.request
import chromadb
import streamlit as st

st.set_page_config(page_title="Ex 4: RAG + Analytics", page_icon="📈", layout="wide")
st.title("📈 RAG Chat with Live Usage Analytics")

OLLAMA_BASE_URL = "http://localhost:11434"


@st.cache_resource
def get_collection():
    client = chromadb.Client()
    return client.get_or_create_collection(
        "rag_analytics_docs", metadata={"hnsw:space": "cosine"}
    )


collection = get_collection()

# ── Session State & Analytics Counters ───────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "total_queries" not in st.session_state:
    st.session_state.total_queries = 0
if "total_tokens" not in st.session_state:
    st.session_state.total_tokens = 0
if "retrieval_latencies_ms" not in st.session_state:
    st.session_state.retrieval_latencies_ms = []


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


def chunk_text(text: str, size: int = 400, overlap: int = 40) -> list[str]:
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


def retrieve_with_timing(query: str, k: int = 3) -> tuple[list[str], float]:
    t0 = time.perf_counter()
    if collection.count() == 0:
        return [], round((time.perf_counter() - t0) * 1000, 2)

    q_emb = embed_texts([query])[0]
    res = collection.query(
        query_embeddings=[q_emb],
        n_results=min(k, collection.count()),
        include=["documents"],
    )
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return res["documents"][0], latency_ms


def stream_rag_with_tokens(system_prompt: str, messages: list[dict], token_counter: dict):
    payload_msgs = [{"role": "system", "content": system_prompt}] + messages
    body = {
        "model": "qwen2.5:1.5b",
        "stream": True,
        "options": {"temperature": 0.2, "num_predict": 400},
        "messages": payload_msgs,
    }
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            if not line:
                continue
            chunk = json.loads(line.decode("utf-8"))
            tok = chunk.get("message", {}).get("content", "")
            if tok:
                yield tok
            if chunk.get("done"):
                in_tok = chunk.get("prompt_eval_count", 0)
                out_tok = chunk.get("eval_count", 0)
                token_counter["used"] = in_tok + out_tok
                break


# ── Sidebar: Upload + Live Usage Analytics Dashboard ─────────────────────────
with st.sidebar:
    st.header("📊 Session Analytics")
    avg_latency = (
        sum(st.session_state.retrieval_latencies_ms)
        / len(st.session_state.retrieval_latencies_ms)
        if st.session_state.retrieval_latencies_ms
        else 0.0
    )

    c1, c2 = st.columns(2)
    c1.metric("Total Queries", st.session_state.total_queries)
    c2.metric("Total Tokens", f"{st.session_state.total_tokens:,}")
    st.metric("Avg Retrieval Latency", f"{avg_latency:.1f} ms")

    st.divider()
    st.header("📁 Documents")
    uploaded = st.file_uploader(
        "Upload .txt or .md", type=["txt", "md"], accept_multiple_files=True
    )
    if uploaded:
        for f in uploaded:
            if f.name not in st.session_state.indexed_files:
                chunks = chunk_text(f.read().decode("utf-8", errors="ignore"))
                if chunks:
                    collection.add(
                        ids=[f"{f.name}_{i}" for i in range(len(chunks))],
                        documents=chunks,
                        embeddings=embed_texts(chunks),
                    )
                st.session_state.indexed_files.append(f.name)
                st.success(f"Indexed {f.name} ({len(chunks)} chunks)")

    if st.button("Reset Session & Metrics", use_container_width=True):
        st.session_state.messages = []
        st.session_state.total_queries = 0
        st.session_state.total_tokens = 0
        st.session_state.retrieval_latencies_ms = []
        st.rerun()


# ── Main Chat Area ───────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    docs, ret_ms = retrieve_with_timing(prompt, k=3)
    st.session_state.total_queries += 1
    st.session_state.retrieval_latencies_ms.append(ret_ms)

    context = "\n\n---\n\n".join(docs) if docs else "No documents uploaded yet."
    sys_prompt = f"Answer concisely using ONLY this context:\n\n{context}"

    token_tracker = {"used": 0}
    with st.chat_message("assistant"):
        reply = st.write_stream(
            stream_rag_with_tokens(sys_prompt, st.session_state.messages, token_tracker)
        )

    # Tambahkan jumlah token yang dipakai (fallback estimasi kata jika Ollama tidak mengembalikan eval_count)
    used = token_tracker["used"] or (len(sys_prompt.split()) + len(reply.split()))
    st.session_state.total_tokens += used
    st.session_state.messages.append({"role": "assistant", "content": reply})

    # Rerun agar metrik di sidebar langsung ter-update seketika
    st.rerun()