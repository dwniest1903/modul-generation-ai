from dataclasses import dataclass
import json
import re
import urllib.request
import chromadb


# ── 1. Struktur Data ─────────────────────────────────────────────────────────
@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


# ── 2. Strategi Chunking (Fixed, Sentence, Recursive) ────────────────────────
def fixed_char_chunk(
    text: str, doc_id: str, chunk_size: int = 512, overlap: int = 64
) -> list[Chunk]:
    chunks = []
    start, idx = 0, 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(
            Chunk(
                text=text[start:end],
                doc_id=doc_id,
                chunk_index=idx,
                char_start=start,
                char_end=end,
            )
        )
        if end == len(text):
            break
        idx += 1
        start += chunk_size - overlap
    return chunks


def sentence_chunk(
    text: str,
    doc_id: str,
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 1,
) -> list[Chunk]:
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
        chunks.append(
            Chunk(
                text=text_chunk,
                doc_id=doc_id,
                chunk_index=len(chunks),
                char_start=0,
                char_end=len(text_chunk),
            )
        )
        if i + sentences_per_chunk >= len(sentences):
            break
    return chunks


def recursive_split(
    text: str,
    doc_id: str,
    chunk_size: int = 512,
    overlap: int = 64,
    separators: list[str] | None = None,
) -> list[Chunk]:
    if separators is None:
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
        Chunk(
            text=c,
            doc_id=doc_id,
            chunk_index=i,
            char_start=0,
            char_end=len(c),
        )
        for i, c in enumerate(chunks_with_overlap)
    ]


# ── 3. Local Embedding & Generation Helpers (Ollama) ─────────────────────────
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


def ollama_chat(
    system: str,
    user: str,
    model: str = "qwen2.5:1.5b",
    temperature: float = 0.2,
    max_tokens: int = 350,
    json_mode: bool = False,
    base_url: str = "http://localhost:11434",
) -> str:
    body: dict = {
        "model": model,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "stop": ["\n\n\n\n", "Therefore, it is not possible"],
        },
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if json_mode:
        body["format"] = "json"

    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["message"]["content"].strip()


# ── 4. Indexer, Retriever, Reranker & Prompt Builder ─────────────────────────
class RAGIndexer:
    def __init__(
        self, collection_name: str, persist_dir: str | None = None
    ):
        if persist_dir:
            self._client = chromadb.PersistentClient(path=persist_dir)
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def collection(self):
        return self._collection

    def index_chunks(
        self, chunks: list[Chunk], extra_metadata: dict | None = None
    ) -> None:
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
            f"Indexed {len(new_chunks)} new chunks. Total: {self._collection.count()}"
        )


class RAGRetriever:
    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        total = self._collection.count()
        if total == 0:
            return []

        q_embedding = embed_texts([query])[0]
        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, total),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        results = self._collection.query(**query_kwargs)
        if not results["documents"] or not results["documents"][0]:
            return []

        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            similarity = 1 - (dist / 2)
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(similarity, 4),
                    metadata=meta,
                )
            )
        return sorted(chunks, key=lambda c: c.score, reverse=True)


def llm_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3,
    model: str = "qwen2.5:1.5b",
) -> list[RetrievedChunk]:
    if not chunks:
        return []

    candidate_texts = "\n\n".join(
        f"[Candidate {i + 1}]\n{chunk.text}" for i, chunk in enumerate(chunks)
    )
    prompt = f"""Score each candidate's relevance to the query on a scale of 0-10.
Return ONLY a JSON object with a "scores" array of integers, one per candidate, in order.

Query: {query}

Candidates:
{candidate_texts}"""

    content = ollama_chat(
        system='Return only valid JSON in the format {"scores": [int, ...]}.',
        user=prompt,
        model=model,
        temperature=0,
        max_tokens=128,
        json_mode=True,
    )

    try:
        raw = json.loads(content)
        scores = (
            raw
            if isinstance(raw, list)
            else (raw.get("scores") or list(raw.values())[0])
        )
        scores = [float(s) for s in scores]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError):
        numbers = re.findall(r"\b(?:10|[0-9])\b", content)
        if len(numbers) >= len(chunks):
            scores = [float(n) for n in numbers[: len(chunks)]]
        else:
            return chunks[:top_k]

    scored = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    reranked = []
    for chunk, llm_score in scored[:top_k]:
        chunk.score = round(min(max(llm_score, 0.0), 10.0) / 10.0, 2)
        reranked.append(chunk)
    return reranked


def retrieve_and_rerank(
    query: str,
    retriever: RAGRetriever,
    first_pass_k: int = 10,
    final_k: int = 3,
    model: str = "qwen2.5:1.5b",
) -> list[RetrievedChunk]:
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k, model=model)


@dataclass
class RAGPromptBuilder:
    system_template: str = """You are a helpful assistant. Answer the user's question
using ONLY the provided context. If the context does not contain enough information
to answer, say "I don't have enough information to answer that."
Do not make up facts. Do not use knowledge outside the provided context."""
    max_context_chars: int = 8000

    def build(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        min_score: float = 0.3,
    ) -> tuple[str, str]:
        relevant = [c for c in chunks if c.score >= min_score]
        if not relevant:
            context = "No relevant context found."
        else:
            context_parts = []
            total_chars = 0
            for i, chunk in enumerate(relevant):
                source_label = f"[Source {i + 1}: {chunk.doc_id}, chunk {chunk.chunk_index}]"
                block = f"{source_label}\n{chunk.text}"
                if total_chars + len(block) > self.max_context_chars:
                    break
                context_parts.append(block)
                total_chars += len(block)
            context = "\n\n---\n\n".join(context_parts)

        user_message = f"""Context:
{context}

---

Question: {query}"""
        return self.system_template, user_message


# ── 5. Complete End-to-End RAG Pipeline ──────────────────────────────────────
class RAGPipeline:
    """
    Complete RAG pipeline: index -> retrieve -> rerank -> generate.
    """

    def __init__(
        self,
        indexer: RAGIndexer,
        retriever: RAGRetriever,
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
    ):
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            else:
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            all_chunks.extend(chunks)
        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
        model: str = "qwen2.5:1.5b",
    ) -> dict:
        """Full RAG query: retrieve -> (rerank) -> generate -> return."""
        # 1. Retrieve (and optional Rerank)
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question,
                self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
                model=model,
            )
        else:
            chunks = self.retriever.retrieve(
                question, k=self.final_k, metadata_filter=metadata_filter
            )

        # 2. Build prompt
        system, user = self.prompt_builder.build(question, chunks)

        # 3. Generate via Local Ollama
        answer = ollama_chat(
            system=system,
            user=user,
            model=model,
            temperature=0.2,
            max_tokens=350,
        )

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {"doc_id": c.doc_id, "score": c.score} for c in chunks
            ],
            "chunks_used": len(chunks),
        }


# ── 6. Pengujian End-to-End ──────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 15.7 - END-TO-END RAG PIPELINE (LOCAL OLLAMA)")
    print("=" * 60)

    indexer = RAGIndexer(collection_name="e2e_rag_collection")
    retriever = RAGRetriever(indexer.collection)
    rag = RAGPipeline(
        indexer=indexer,
        retriever=retriever,
        use_reranking=True,
        first_pass_k=4,
        final_k=2,
    )

    sample_texts = [
        "Chunking is the most impactful decision in RAG. A chunk size of 256 to 512 tokens works well for dense technical text, while 128 to 256 tokens is ideal for Q&A.",
        "An overlap of 10 to 15 percent of the chunk size preserves semantic context across chunk boundaries so sentences are not abruptly lost.",
        "Stale index occurs when the vector store has not been updated with newly added or modified documents.",
    ]
    sample_ids = ["doc_chunk_size", "doc_overlap", "doc_failure_modes"]

    print("\n1. Indexing documents...")
    rag.add_documents(
        sample_texts, sample_ids, strategy="recursive", chunk_size=200, overlap=25
    )

    print("\n2. Querying RAG Pipeline (Pertanyaan sesuai konteks)...")
    res1 = rag.query(
        "What chunk size is recommended for Q&A and what overlap percentage should be used?"
    )
    print(f"Question    : {res1['question']}")
    print(f"Answer      : {res1['answer']}")
    print(f"Sources     : {res1['sources']}")

    print("\n3. Querying RAG Pipeline (Pertanyaan di luar konteks - Uji Anti-Halusinasi)...")
    res2 = rag.query("Who won the 2022 FIFA World Cup?")
    print(f"Question    : {res2['question']}")
    print(f"Answer      : {res2['answer']}")
    print(f"Sources     : {res2['sources']}")