import time
from typing import Optional
import uuid
import chromadb
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from src.models.requests import EmbedRequest
from src.models.responses import EmbedResponse
from src.services.llm import embed_texts, generate_chat_with_usage
from src.utils.conversation_store import conversation_store
from src.utils.metrics import LLM_TOKENS_TOTAL
from src.utils.observability_store import cost_tracker, hallucination_monitor
from src.utils.tracer import tracer

router = APIRouter()


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1)
    collection_name: str = Field(default="default")
    k: int = Field(default=5, ge=1, le=20)
    model: str = Field(default="qwen2.5:1.5b")
    metadata_filter: Optional[dict] = None
    session_id: Optional[str] = Field(default=None, max_length=128)


class RAGResponse(BaseModel):
    answer: str
    sources: list[dict]
    chunks_used: int
    latency_ms: float
    trace_id: Optional[str] = None


@router.get("/traces/{trace_id}")
async def get_trace_spans(trace_id: str) -> dict:
    spans = tracer.get_trace(trace_id)
    if not spans:
        raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
    return {
        "trace_id": trace_id,
        "span_count": len(spans),
        "spans": [s.to_dict() for s in spans],
    }


@router.post("/embed", response_model=EmbedResponse)
async def create_embeddings(request: EmbedRequest) -> EmbedResponse:
    vectors = await embed_texts(request.texts, model=request.model)
    dimensions = len(vectors[0]) if vectors else 0
    return EmbedResponse(embeddings=vectors, model=request.model, dimensions=dimensions)


def _simple_keyword_rerank(query: str, items: list[dict]) -> list[dict]:
    """Lightweight lexical overlap + vector similarity reranker."""
    q_terms = set(query.lower().split())
    for item in items:
        doc_terms = set(item["text"].lower().split())
        overlap = len(q_terms & doc_terms) / max(len(q_terms), 1)
        item["rerank_score"] = round(0.7 * item["vector_score"] + 0.3 * overlap, 4)
    return sorted(items, key=lambda x: x["rerank_score"], reverse=True)


@router.post("/rag/query", response_model=RAGResponse)
async def rag_query(request: RAGRequest, req: Request) -> RAGResponse:
    start = time.perf_counter()
    tid = str(uuid.uuid4())[:8]

    async with tracer.aspan("rag_request", trace_id=tid, question=request.query[:80]) as root:
        # Span 1: embedding
        async with tracer.aspan("embedding", trace_id=tid, parent_id=root.span_id, model="nomic-embed-text") as emb_span:
            q_vector = (await embed_texts([request.query]))[0]
            emb_span.set("vector_dim", len(q_vector))

        # Span 2: retrieval
        async with tracer.aspan("retrieval", trace_id=tid, parent_id=root.span_id, collection=request.collection_name) as ret_span:
            collection = getattr(req.app.state, "chroma_collections", {}).get(request.collection_name)
            if collection is None or collection.count() == 0:
                raise HTTPException(
                    status_code=404,
                    detail=f"Collection '{request.collection_name}' not found or empty.",
                )

            query_kwargs: dict = {
                "query_embeddings": [q_vector],
                "n_results": min(request.k, collection.count()),
                "include": ["documents", "distances", "metadatas"],
            }
            if request.metadata_filter:
                query_kwargs["where"] = request.metadata_filter

            results = collection.query(**query_kwargs)
            chunks = results["documents"][0]
            metas = results["metadatas"][0]
            dists = results["distances"][0]
            ret_span.set("chunks_retrieved", len(chunks))

        if not chunks:
            root.set("total_chunks", 0)
            return RAGResponse(
                answer="No relevant documents found.",
                sources=[],
                chunks_used=0,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
                trace_id=tid,
            )

        # Span 3: reranking
        async with tracer.aspan("reranking", trace_id=tid, parent_id=root.span_id) as rrk_span:
            candidates = [
                {
                    "text": chunk,
                    "meta": meta,
                    "vector_score": round(1 - dist / 2, 4),
                }
                for chunk, dist, meta in zip(chunks, dists, metas)
            ]
            reranked = _simple_keyword_rerank(request.query, candidates)
            rrk_span.set("top_rerank_score", reranked[0]["rerank_score"])

        # Span 4: generation
        async with tracer.aspan("generation", trace_id=tid, parent_id=root.span_id, model=request.model) as gen_span:
            context = "\n\n---\n\n".join(item["text"] for item in reranked)
            system_prompt = (
                "Answer the question using ONLY the provided context.\n"
                "If the context is insufficient, say so clearly. Do not hallucinate."
            )
            response = await generate_chat_with_usage(
                messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {request.query}"}],
                model=request.model,
                temperature=0.1,
                max_tokens=1024,
                system_prompt=system_prompt,
            )
            gen_span.set("answer_chars", len(response["text"]))
            gen_span.set("input_tokens", response["input_tokens"])
            gen_span.set("output_tokens", response["output_tokens"])

        root.set("total_chunks", len(reranked))

    LLM_TOKENS_TOTAL.labels(model=request.model, token_type="input").inc(response["input_tokens"])
    LLM_TOKENS_TOTAL.labels(model=request.model, token_type="output").inc(response["output_tokens"])

    # Exercise 4: Record cost attribution
    cost_tracker.record(
        session_id=request.session_id,
        endpoint="rag_query",
        model=request.model,
        input_tokens=response["input_tokens"],
        output_tokens=response["output_tokens"],
    )

    # Exercise 3: Random 10% HallucinationMonitor sampling
    hallucination_monitor.maybe_evaluate(
        question=request.query,
        answer=response["text"],
        context=context,
        session_id=request.session_id,
    )

    conversation_store.add_turn(
        session_id=request.session_id,
        user_content=request.query,
        assistant_content=response["text"],
        endpoint="rag_query",
    )

    sources = [
        {"text": item["text"][:100], "score": item["rerank_score"], **item["meta"]}
        for item in reranked
    ]
    return RAGResponse(
        answer=response["text"],
        sources=sources,
        chunks_used=len(reranked),
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
        trace_id=tid,
    )


@router.post("/rag/index")
async def index_documents(req: Request, body: dict) -> dict:
    collection_name = body.get("collection_name", "default")
    documents = body.get("documents", [])
    if not documents:
        raise HTTPException(status_code=400, detail="No documents provided.")
    if not hasattr(req.app.state, "chroma_collections"):
        req.app.state.chroma_client = chromadb.Client()
        req.app.state.chroma_collections = {}
    if collection_name not in req.app.state.chroma_collections:
        req.app.state.chroma_collections[collection_name] = req.app.state.chroma_client.get_or_create_collection(
            collection_name, metadata={"hnsw:space": "cosine"}
        )
    col = req.app.state.chroma_collections[collection_name]
    texts = [d["text"] for d in documents]
    metas = [d.get("metadata") or {"source": "manual"} for d in documents]
    embeddings = await embed_texts(texts)
    col.upsert(
        ids=[f"{collection_name}_{i}_{abs(hash(t)) % 10**8}" for i, t in enumerate(texts)],
        documents=texts,
        embeddings=embeddings,
        metadatas=metas,
    )
    return {"indexed": len(documents), "collection": collection_name, "total": col.count()}
