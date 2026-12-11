from dataclasses import dataclass
import json
import urllib.request
import chromadb


# ── 1. Struktur Data ─────────────────────────────────────────────────────────
@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


# ── 2. Local Ollama Helpers (Embedding & Chat) ───────────────────────────────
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
    temperature: float = 0.0,
    max_tokens: int = 250,
    json_mode: bool = False,
    base_url: str = "http://localhost:11434",
) -> str:
    body: dict = {
        "model": model,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "stop": ["\n\n\n\n"],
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


# ── 3. Retriever Pipeline ────────────────────────────────────────────────────
class RAGRetriever:
    def __init__(self, collection):
        self._collection = collection

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        total = self._collection.count()
        if total == 0:
            return []

        q_emb = embed_texts([query])[0]
        results = self._collection.query(
            query_embeddings=[q_emb],
            n_results=min(k, total),
            include=["documents", "distances", "metadatas"],
        )

        if not results["documents"] or not results["documents"][0]:
            return []

        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(1 - dist / 2, 4),
                    metadata=meta,
                )
            )
        return sorted(chunks, key=lambda c: c.score, reverse=True)


# ── 4. Multi-Hop Reasoning Functions ─────────────────────────────────────────
def extract_follow_up_queries(
    original_question: str,
    retrieved_context: str,
    answer_so_far: str = "[not yet generated]",
    model: str = "qwen2.5:1.5b",
) -> dict:
    """
    After a retrieval round, ask the local LLM if additional queries
    are needed to fully answer the question.
    """
    system_prompt = """Analyse whether the retrieved context contains ALL facts needed to fully answer the question.
If a piece of information is missing (e.g., an entity or method mentioned in the context needs further explanation), set "needs_more": true and provide 1-2 specific follow-up search queries.
If the context already has enough facts to answer completely, set "needs_more": false and "follow_up_queries": [].

Return ONLY valid JSON:
{"needs_more": true|false, "follow_up_queries": ["query1"]}"""

    user_prompt = f"""Original question: {original_question}

Retrieved context:
{retrieved_context}

Partial answer: {answer_so_far}

Does the context fully answer the question? If not, what else needs to be retrieved?"""

    raw_response = ollama_chat(
        system=system_prompt,
        user=user_prompt,
        model=model,
        temperature=0.0,
        max_tokens=180,
        json_mode=True,
    )

    try:
        parsed = json.loads(raw_response)
        return {
            "needs_more": bool(parsed.get("needs_more", False)),
            "follow_up_queries": [
                str(q).strip()
                for q in parsed.get("follow_up_queries", [])
                if str(q).strip()
            ],
        }
    except (json.JSONDecodeError, TypeError, AttributeError):
        return {"needs_more": False, "follow_up_queries": []}


def multi_hop_rag(
    question: str,
    retriever: RAGRetriever,
    max_hops: int = 3,
    k_per_hop: int = 2,
    model: str = "qwen2.5:1.5b",
) -> dict:
    """
    Multi-hop RAG: iteratively retrieve and check if more context is needed.
    Hop 1: Retrieve for original question
    Hop 2+: Use LLM to decide if more retrieval is needed and what to search for
    """
    all_chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    queries_used = [question]

    print(f"  Hop 1: searching for '{question}'")

    for hop in range(max_hops):
        current_query = queries_used[-1]
        new_chunks = retriever.retrieve(current_query, k=k_per_hop)

        for chunk in new_chunks:
            chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(chunk)

        if hop == max_hops - 1:
            break  # Last hop - skip follow-up check

        # Check if we need another hop
        context_so_far = "\n\n".join(c.text for c in all_chunks)
        check = extract_follow_up_queries(
            original_question=question,
            retrieved_context=context_so_far[:2000],
            answer_so_far="[not yet generated]",
            model=model,
        )

        if not check.get("needs_more") or not check.get("follow_up_queries"):
            break

        # Ambil query baru yang belum pernah dipakai
        next_query = None
        for q in check["follow_up_queries"]:
            if q.lower() not in {used.lower() for used in queries_used}:
                next_query = q
                break

        if not next_query:
            break

        queries_used.append(next_query)
        print(f"  Hop {hop + 2}: searching for '{next_query}'")

    # Sintesis jawaban akhir berdasarkan seluruh bukti lintas-dokumen
    final_context = "\n\n---\n\n".join(
        f"[{c.doc_id}] {c.text}" for c in all_chunks
    )
    final_answer = ollama_chat(
        system="Answer the question concisely using ONLY the provided context.",
        user=f"Context:\n{final_context}\n\nQuestion: {question}",
        model=model,
        temperature=0.2,
        max_tokens=250,
    )

    return {
        "answer": final_answer,
        "chunks": all_chunks,
        "hops": len(queries_used),
        "queries_used": queries_used,
    }


# ── 5. Pengujian Multi-Hop Reasoning ─────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 65)
    print("MODULE 16.5 - MULTI-HOP REASONING (LOCAL OLLAMA)")
    print("=" * 65)

    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection(
        name="multihop_demo", metadata={"hnsw:space": "cosine"}
    )

    # Dokumen dibuat terpisah sehingga butuh 2 lompatan (hops) untuk menjawab pertanyaan
    docs = [
        (
            "doc_project_alpha",
            "Project Alpha is the internal name for our enterprise search system. Its core retrieval engine uses the Borealis Indexing Algorithm.",
        ),
        (
            "doc_borealis_spec",
            "The Borealis Indexing Algorithm combines HNSW vector graphs with BM25 lexical inverted indexes and runs on a default chunk size of 384 tokens.",
        ),
        (
            "doc_unrelated",
            "Company cafeteria opens from 08:00 AM to 03:00 PM on weekdays.",
        ),
    ]

    collection.add(
        ids=[d[0] for d in docs],
        documents=[d[1] for d in docs],
        embeddings=embed_texts([d[1] for d in docs]),
        metadatas=[{"doc_id": d[0], "chunk_index": 0} for d in docs],
    )

    retriever = RAGRetriever(collection)
    question = "What default chunk size is used by the retrieval engine of Project Alpha?"

    print(f"\nOriginal Question: '{question}'\n")
    result = multi_hop_rag(question, retriever, max_hops=3, k_per_hop=1)

    print(f"\nTotal Hops   : {result['hops']}")
    print(f"Queries Used : {result['queries_used']}")
    print(f"Sources Found: {[c.doc_id for c in result['chunks']]}")
    print(f"Final Answer : {result['answer']}")