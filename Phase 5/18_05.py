import json
from pathlib import Path
import time
import urllib.error
import urllib.request
import chromadb
import streamlit as st

st.set_page_config(page_title="18.5 Performance Patterns", page_icon="⚡", layout="centered")
st.title("⚡ Streamlit Performance Patterns (Local Ollama)")

OLLAMA_BASE_URL = "http://localhost:11434"


# ── 1. @st.cache_resource: Untuk objek berat / koneksi DB ────────────────────
@st.cache_resource
def get_vector_store(persist_dir: str = "./chroma_perf_db"):
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection(
        "docs", metadata={"hnsw:space": "cosine"}
    )


# ── 2. @st.cache_data: Untuk data serialisable (list, dict, DataFrame) ───────
@st.cache_data(ttl=3600)  # expire after 1 hour
def load_benchmark_results(filepath: str) -> list[dict]:
    path = Path(filepath)
    if not path.exists():
        sample_data = [
            {"method": "BM25", "precision_at_3": 0.667, "latency_ms": 4},
            {"method": "Dense (Ollama)", "precision_at_3": 0.833, "latency_ms": 45},
            {"method": "RRF Hybrid", "precision_at_3": 0.944, "latency_ms": 52},
        ]
        path.write_text(json.dumps(sample_data, indent=2), encoding="utf-8")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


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


# ── 3. Progress indicators untuk operasi panjang ─────────────────────────────
def index_with_progress(texts: list[str], filenames: list[str]) -> None:
    collection = get_vector_store()
    progress = st.progress(0, text="Indexing documents...")
    status = st.empty()

    for i, (text, name) in enumerate(zip(texts, filenames)):
        status.caption(f"Processing {name}...")
        emb = embed_texts([text])[0]
        collection.upsert(
            ids=[f"doc_{name}"],
            documents=[text],
            embeddings=[emb],
            metadatas=[{"filename": name}],
        )
        time.sleep(0.2)  # jeda singkat agar animasi progress terlihat jelas
        progress.progress(
            (i + 1) / len(texts), text=f"Indexed {i + 1}/{len(texts)}"
        )

    progress.empty()
    status.empty()
    st.success(f"Indexed {len(texts)} documents into persistent ChromaDB! (Total chunks: {collection.count()})")


# ── UI Demo ──────────────────────────────────────────────────────────────────
st.subheader("1. Cached Benchmark Data (`@st.cache_data`)")
bench_data = load_benchmark_results("./benchmark_cache_demo.json")
st.dataframe(bench_data, use_container_width=True)

st.divider()
st.subheader("2. Batch Indexing with Progress Bar (`@st.cache_resource`)")

sample_texts = [
    "Hypothetical Document Embeddings (HyDE) synthesizes a hypothetical answer first.",
    "Reciprocal Rank Fusion (RRF) merges rankings using 1 / (k + rank).",
    "WindowMemory keeps the last N conversation turns to bound token usage.",
    "PersistentSession stores conversation history and entities in SQLite.",
]
sample_names = ["hyde_notes.md", "rrf_notes.md", "window_mem.md", "sqlite_mem.md"]

if st.button("Run Batch Indexing Demo", type="primary"):
    index_with_progress(sample_texts, sample_names)