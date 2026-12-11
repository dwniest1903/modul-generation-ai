import chromadb
import streamlit as st
from utils.clients import embed_texts


@st.cache_resource
def get_chroma_client():
    return chromadb.Client()


def get_collection(name: str = "multipage_rag"):
    return get_chroma_client().get_or_create_collection(
        name=name, metadata={"hnsw:space": "cosine"}
    )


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


def add_document(text: str, filename: str, doc_prefix: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0
    col = get_collection()
    col.add(
        ids=[f"{doc_prefix}_c{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embed_texts(chunks),
        metadatas=[{"filename": filename, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)


def search_docs(query: str, k: int = 3) -> list[tuple[str, dict]]:
    col = get_collection()
    if col.count() == 0:
        return []
    q_emb = embed_texts([query])[0]
    res = col.query(
        query_embeddings=[q_emb],
        n_results=min(k, col.count()),
        include=["documents", "metadatas"],
    )
    return list(zip(res["documents"][0], res["metadatas"][0]))