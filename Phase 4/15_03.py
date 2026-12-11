from dataclasses import dataclass
import os
import urllib.request
import json
import chromadb
from dotenv import load_dotenv

load_dotenv()


# ── Struktur Data Chunk ──────────────────────────────────────────────────────
@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


def recursive_split(
    text: str,
    doc_id: str,
    chunk_size: int = 200,
    overlap: int = 30,
) -> list[Chunk]:
    """Helper chunking sederhana untuk demonstrasi indexing."""
    separators = ["\n\n", "\n", ". ", " ", ""]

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
        Chunk(text=c, doc_id=doc_id, chunk_index=i, char_start=0, char_end=len(c))
        for i, c in enumerate(chunks_with_overlap)
    ]


# ── 1. Local Embedding via Ollama API ────────────────────────────────────────
def embed_texts(
    texts: list[str],
    model: str = "nomic-embed-text",  # Bisa diganti "qwen2.5:1.5b" jika belum pull nomic-embed-text
    base_url: str = "http://localhost:11434",
) -> list[list[float]]:
    """Embed a list of texts locally using Ollama's /api/embed endpoint."""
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
                # Fallback otomatis ke qwen2.5:1.5b jika nomic-embed-text belum di-pull
                return embed_texts(texts, model="qwen2.5:1.5b", base_url=base_url)
            raise

    return all_embeddings


# ── 2. Indexing Pipeline (ChromaDB) ──────────────────────────────────────────
class RAGIndexer:
    """
    Builds and manages a ChromaDB collection for RAG retrieval.
    Accepts pre-chunked Chunk objects, embeds them, and stores with metadata.
    """

    def __init__(
        self, collection_name: str, persist_dir: str = "./rag_index_db"
    ):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def index_chunks(
        self, chunks: list[Chunk], extra_metadata: dict | None = None
    ) -> None:
        """Embed and store chunks. Skips chunks already present by ID."""
        new_chunks = []
        for chunk in chunks:
            chunk_id = f"{chunk.doc_id}_chunk_{chunk.chunk_index}"
            existing = self._collection.get(ids=[chunk_id])
            if not existing["ids"]:
                new_chunks.append((chunk_id, chunk))

        if not new_chunks:
            print("All chunks already indexed.")
            return

        texts = [c.text for _, c in new_chunks]
        embeddings = embed_texts(texts)
        ids = [cid for cid, _ in new_chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
                **(extra_metadata or {}),
            }
            for _, c in new_chunks
        ]

        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(
            f"Indexed {len(new_chunks)} new chunks. Total in DB: {self._collection.count()}"
        )

    def delete_document(self, doc_id: str) -> None:
        """Remove all chunks belonging to a document."""
        results = self._collection.get(where={"doc_id": {"$eq": doc_id}})
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
            print(
                f"Deleted {len(results['ids'])} chunks for doc '{doc_id}'"
            )

    @property
    def count(self) -> int:
        return self._collection.count()


# ── 3. Pengujian Pipeline ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 15.3 - EMBEDDING AND INDEXING PIPELINE (LOCAL)")
    print("=" * 60)

    sample_doc = """
    Retrieval-Augmented Generation (RAG) improves LLM responses by fetching relevant
    external facts before generating an answer. First, documents are split into chunks.
    Second, those chunks are converted into dense vectors using an embedding model.
    Third, vectors are stored inside a vector database such as ChromaDB for fast cosine search.
    """

    chunks = recursive_split(sample_doc.strip(), doc_id="doc_rag_overview")
    print(f"Jumlah chunks dibuat: {len(chunks)}")

    indexer = RAGIndexer(collection_name="rag_fundamentals")
    indexer.index_chunks(chunks, extra_metadata={"source": "modul_15"})
    print(f"Total dokumen tersimpan di ChromaDB: {indexer.count}")