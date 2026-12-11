import json
import os
import time
from typing import AsyncGenerator, Optional
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Security
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
import httpx
from src.models.requests import ChatRequest
from src.models.responses import ChatResponse
from src.services.llm import generate_chat_with_usage
from src.utils.conversation_store import conversation_store
from src.utils.metrics import LLM_TOKENS_TOTAL
from src.utils.observability_store import cost_tracker, hallucination_monitor
from src.utils.rate_limit import RateLimiter, log_to_db

router = APIRouter()
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)
rate_limiter = RateLimiter(requests_per_minute=30)


async def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    valid_keys = set(os.environ.get("API_KEYS", "dev-key-123,local-dev-key").split(","))
    if api_key not in valid_keys:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key


async def rate_limit_dep(req: Request, api_key: str = Depends(verify_api_key)) -> str:
    await rate_limiter.check(api_key)
    return api_key


@router.get("/sessions/{session_id}")
async def get_session_history(session_id: str) -> dict:
    messages = conversation_store.get_session(session_id)
    if not messages:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return {"session_id": session_id, "message_count": len(messages), "messages": messages}


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    req: Request,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(rate_limit_dep),
) -> ChatResponse:
    start = time.perf_counter()
    api_messages = [{"role": m.role, "content": m.content} for m in request.messages]
    result = await generate_chat_with_usage(
        messages=api_messages,
        model=request.model,
        temperature=request.temperature,
        max_tokens=request.max_tokens,
        system_prompt=request.system_prompt,
    )
    latency = round((time.perf_counter() - start) * 1000, 2)
    in_tok = result["input_tokens"]
    out_tok = result["output_tokens"]
    total_tokens = in_tok + out_tok

    if hasattr(req.app.state, "tokens_total"):
        req.app.state.tokens_total += total_tokens

    LLM_TOKENS_TOTAL.labels(model=request.model, token_type="input").inc(in_tok)
    LLM_TOKENS_TOTAL.labels(model=request.model, token_type="output").inc(out_tok)

    # Exercise 4: Cost attribution
    cost_tracker.record(
        session_id=request.session_id,
        endpoint="chat",
        model=request.model,
        input_tokens=in_tok,
        output_tokens=out_tok,
    )

    user_query = request.messages[-1].content
    # Exercise 3: Random 10% HallucinationMonitor sampling
    hallucination_monitor.maybe_evaluate(
        question=user_query,
        answer=result["text"],
        context=request.system_prompt or user_query,
        session_id=request.session_id,
    )

    conversation_store.add_turn(
        session_id=request.session_id,
        user_content=user_query,
        assistant_content=result["text"],
        endpoint="chat",
    )

    background_tasks.add_task(
        log_to_db,
        request.session_id or "anonymous",
        user_query,
        result["text"],
        total_tokens,
        latency,
    )
    return ChatResponse(
        response=result["text"],
        session_id=request.session_id,
        model=request.model,
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency_ms=latency,
    )


async def stream_chat_response(
    client: httpx.AsyncClient,
    messages: list[dict],
    model: str,
    temperature: float,
    max_tokens: int,
    system_prompt: Optional[str],
    session_id: Optional[str] = None,
) -> AsyncGenerator[str, None]:
    payload_msgs = []
    if system_prompt:
        payload_msgs.append({"role": "system", "content": system_prompt})
    payload_msgs.extend(messages)
    payload = {
        "model": model,
        "stream": True,
        "options": {"temperature": temperature, "num_predict": max_tokens},
        "messages": payload_msgs,
    }
    full_reply: list[str] = []
    try:
        async with client.stream("POST", "/api/chat", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                token_text = chunk.get("message", {}).get("content", "")
                if token_text:
                    full_reply.append(token_text)
                    event = json.dumps({"type": "token", "content": token_text})
                    yield f"data: {event}\n\n"
                if chunk.get("done"):
                    in_tok = chunk.get("prompt_eval_count") or max(1, sum(len(m["content"].split()) for m in payload_msgs))
                    out_tok = chunk.get("eval_count") or max(1, len("".join(full_reply).split()))
                    LLM_TOKENS_TOTAL.labels(model=model, token_type="input").inc(in_tok)
                    LLM_TOKENS_TOTAL.labels(model=model, token_type="output").inc(out_tok)
                    cost_tracker.record(
                        session_id=session_id,
                        endpoint="chat_stream",
                        model=model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                    )
                    conversation_store.add_turn(
                        session_id=session_id,
                        user_content=messages[-1]["content"],
                        assistant_content="".join(full_reply),
                        endpoint="chat_stream",
                    )
                    done_event = json.dumps({
                        "type": "done",
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                    })
                    yield f"data: {done_event}\n\n"
                    break
    except Exception as e:
        error_event = json.dumps({"type": "error", "detail": str(e)})
        yield f"data: {error_event}\n\n"


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    req: Request,
    api_key: str = Depends(rate_limit_dep),
) -> StreamingResponse:
    client: httpx.AsyncClient = req.app.state.ollama_client
    api_messages = [{"role": m.role, "content": m.content} for m in request.messages]
    return StreamingResponse(
        stream_chat_response(
            client=client,
            messages=api_messages,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            system_prompt=request.system_prompt,
            session_id=request.session_id,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Transfer-Encoding": "chunked",
        },
    )
