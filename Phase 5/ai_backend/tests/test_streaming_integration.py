import json
import httpx
import pytest
from src.main import app


@pytest.mark.asyncio
async def test_streaming_sse_integration():
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=60.0) as client:
            payload = {
                "messages": [{"role": "user", "content": "Sebutkan 2 alat musik tradisional Indonesia."}],
                "model": "qwen2.5:1.5b",
                "stream": True,
                "max_tokens": 40,
            }
            sse_events: list[dict] = []

            async with client.stream(
                "POST",
                "/v1/chat/stream",
                headers={"X-API-Key": "dev-key-123"},
                json=payload,
            ) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers.get("content-type", "")

                async for raw_line in resp.aiter_lines():
                    if not raw_line:
                        continue
                    # (a) Verify valid SSE format ("data: <json>")
                    assert raw_line.startswith("data: "), f"Invalid SSE line: {raw_line}"
                    event = json.loads(raw_line[6:])
                    assert "type" in event
                    sse_events.append(event)

            # (b) Verify a 'done' event arrives at the end
            assert len(sse_events) >= 2
            done_event = sse_events[-1]
            assert done_event["type"] == "done"

            # (c) Verify total token count in the 'done' event is positive
            total_tokens = done_event.get("input_tokens", 0) + done_event.get("output_tokens", 0)
            assert total_tokens > 0
