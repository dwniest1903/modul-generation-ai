import os
from pathlib import Path
import chromadb
from dotenv import load_dotenv
import httpx
from src.ingestion import ingest_file

load_dotenv()

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
CHROMA_DIR = str(Path(__file__).resolve().parents[1] / "data" / "chroma_db")


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed texts in batches of 100 using local Ollama embedding model."""
    embeddings: list[list[float]] = []
    with httpx.Client(timeout=60.0) as client:
        for i in range(0, len(texts), 100):
            batch = texts[i : i + 100]
            resp = client.post(
                f"{OLLAMA_BASE_URL}/api/embed",
                json={"model": EMBED_MODEL, "input": batch},
            )
            resp.raise_for_status()
            embeddings.extend(resp.json()["embeddings"])
    return embeddings


class ResearchIndex:
    """Manages a persistent ChromaDB collection for the research assistant."""

    def __init__(self, persist_dir: str = CHROMA_DIR):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._chroma = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._chroma.get_or_create_collection(
            name="research_docs",
            metadata={"hnsw:space": "cosine"},
        )

    def indexed_sources(self) -> list[str]:
        """Return list of unique source filenames in the index."""
        if self._collection.count() == 0:
            return []
        results = self._collection.get(include=["metadatas"])
        return sorted({m["source"] for m in results["metadatas"]})

    def is_indexed(self, filename: str) -> bool:
        return filename in self.indexed_sources()

    def add_file(self, path: str, original_name: str | None = None, chunk_size: int = 800, overlap: int = 100) -> int:
        """Ingest, embed, and index a file. Returns number of chunks added."""
        chunks = ingest_file(path, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            return 0

        if original_name:
            for c in chunks:
                c.source = original_name
                c.__post_init__()

        existing_ids = set(self._collection.get(include=[])["ids"])
        new_chunks = [c for c in chunks if c.doc_id not in existing_ids]
        if not new_chunks:
            return 0

        texts = [c.text for c in new_chunks]
        embeddings = embed_texts(texts)
        ids = [c.doc_id for c in new_chunks]
        metadatas = [
            {
                "source": c.source,
                "page": c.page or 0,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
            }
            for c in new_chunks
        ]
        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(new_chunks)

    def remove_file(self, filename: str) -> int:
        """Remove all chunks for a given source file."""
        results = self._collection.get(
            where={"source": {"": filename}},
            include=[],
        )
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
        return len(results["ids"])

    @property
    def total_chunks(self) -> int:
        return self._collection.count()
