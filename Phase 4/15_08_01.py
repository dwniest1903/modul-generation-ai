import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import urllib.request
import chromadb


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


# ── Strategi Chunking ────────────────────────────────────────────────────────
def fixed_char_chunk(
    text: str, doc_id: str, chunk_size: int = 400, overlap: int = 50
) -> list[Chunk]:
    chunks = []
    start, idx = 0, 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(
            Chunk(text[start:end], doc_id, idx, start, end)
        )
        if end == len(text):
            break
        idx += 1
        start += max(1, chunk_size - overlap)
    return chunks


def sentence_chunk(
    text: str, doc_id: str, chunk_size: int = 400, overlap: int = 50
) -> list[Chunk]:
    # Estimasi jumlah kalimat dari chunk_size (~80 karakter/kalimat)
    sentences_per_chunk = max(1, chunk_size // 80)
    overlap_sentences = 1 if overlap > 0 else 0
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", text.strip())
        if s.strip()
    ]
    chunks = []
    step = max(1, sentences_per_chunk - overlap_sentences)
    for i in range(0, len(sentences), step):
        batch = sentences[i : i + sentences_per_chunk]
        text_chunk = " ".join(batch)
        chunks.append(Chunk(text_chunk, doc_id, len(chunks), 0, len(text_chunk)))
        if i + sentences_per_chunk >= len(sentences):
            break
    return chunks


def recursive_split(
    text: str, doc_id: str, chunk_size: int = 400, overlap: int = 50
) -> list[Chunk]:
    separators = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]

    def _split(t: str, seps: list[str]) -> list[str]:
        if not seps or len(t) <= chunk_size:
            return [t]
        sep = seps[0]
        parts = t.split(sep) if sep else list(t)
        res, curr = [], ""
        for p in parts:
            cand = (curr + sep + p) if curr else p
            if len(cand) > chunk_size and curr:
                res.append(curr)
                curr = p
            else:
                curr = cand
        if curr:
            res.append(curr)

        final = []
        for c in res:
            if len(c) > chunk_size:
                final.extend(_split(c, seps[1:]))
            else:
                final.append(c)
        return final

    raw_chunks = _split(text, separators)
    chunks_with_overlap = []
    for i, c in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            prev = raw_chunks[i - 1]
            suffix = prev[-overlap:] if len(prev) > overlap else prev
            c = suffix + c
        chunks_with_overlap.append(c)

    return [
        Chunk(c, doc_id, i, 0, len(c))
        for i, c in enumerate(chunks_with_overlap)
    ]


# ── Local Ollama Embedding ───────────────────────────────────────────────────
def embed_texts(
    texts: list[str],
    model: str = "nomic-embed-text",
    base_url: str = "http://localhost:11434",
) -> list[list[float]]:
    BATCH_SIZE = 50
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        payload = json.dumps({"model": model, "input": batch}).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                all_embeddings.extend(data["embeddings"])
        except urllib.error.HTTPError as e:
            if e.code == 404 and model != "qwen2.5:1.5b":
                return embed_texts(texts, model="qwen2.5:1.5b", base_url=base_url)
            raise
    return all_embeddings


# ── CLI Ingestion Logic ──────────────────────────────────────────────────────
def ingest_directory(
    input_dir: Path,
    collection_name: str,
    persist_dir: str,
    strategy: str,
    chunk_size: int,
    overlap: int,
) -> None:
    if not input_dir.exists():
        print(f"[Info] Folder '{input_dir}' tidak ditemukan. Membuat sampel dokumen...")
        input_dir.mkdir(parents=True, exist_ok=True)
        (input_dir / "rag_notes.md").write_text(
            "# RAG Architecture\nRAG consists of Indexing, Retrieval, and Generation.\nChunking splits long documents into semantic pieces.",
            encoding="utf-8",
        )
        (input_dir / "vector_db.txt").write_text(
            "ChromaDB stores vector embeddings and supports cosine similarity search with metadata filters.",
            encoding="utf-8",
        )

    files = list(input_dir.rglob("*.txt")) + list(input_dir.rglob("*.md"))
    if not files:
        print(f"Tidak ada file .txt atau .md di '{input_dir}'.")
        return

    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(
        name=collection_name, metadata={"hnsw:space": "cosine"}
    )

    all_chunks: list[tuple[Chunk, str]] = []
    for file_path in files:
        content = file_path.read_text(encoding="utf-8").strip()
        if not content:
            continue
        doc_id = file_path.stem
        if strategy == "fixed":
            chunks = fixed_char_chunk(content, doc_id, chunk_size, overlap)
        elif strategy == "sentence":
            chunks = sentence_chunk(content, doc_id, chunk_size, overlap)
        else:
            chunks = recursive_split(content, doc_id, chunk_size, overlap)

        for c in chunks:
            all_chunks.append((c, str(file_path)))

    new_items = []
    for chunk, source_path in all_chunks:
        cid = f"{chunk.doc_id}_{strategy}_chunk_{chunk.chunk_index}"
        if not collection.get(ids=[cid])["ids"]:
            new_items.append((cid, chunk, source_path))

    if not new_items:
        print("Seluruh chunk sudah terindeks di koleksi.")
        return

    texts = [item[1].text for item in new_items]
    embeddings = embed_texts(texts)

    collection.add(
        ids=[item[0] for item in new_items],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "doc_id": item[1].doc_id,
                "chunk_index": item[1].chunk_index,
                "source_file": item[2],
                "strategy": strategy,
            }
            for item in new_items
        ],
    )

    print(f"File dipindai      : {len(files)} file (.txt/.md)")
    print(f"Strategi chunking  : {strategy} (size={chunk_size}, overlap={overlap})")
    print(f"Chunk baru diindeks: {len(new_items)}")
    print(f"Total di ChromaDB  : {collection.count()} (koleksi: '{collection_name}')")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Document Ingestion CLI for RAG")
    parser.add_argument("--input-dir", type=str, default="./docs", help="Direktori dokumen sumber")
    parser.add_argument("--collection", type=str, default="cli_docs_collection", help="Nama koleksi ChromaDB")
    parser.add_argument("--persist-dir", type=str, default="./rag_cli_db", help="Direktori penyimpanan ChromaDB")
    parser.add_argument("--chunk-strategy", choices=["fixed", "recursive", "sentence"], default="recursive")
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=50)

    args = parser.parse_args()
    ingest_directory(
        input_dir=Path(args.input_dir),
        collection_name=args.collection,
        persist_dir=args.persist_dir,
        strategy=args.chunk_strategy,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )