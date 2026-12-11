import os
import time
from fastapi import APIRouter, Request
from pydantic import BaseModel

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    uptime_s: float
    version: str
    checks: dict


@router.get("/health", response_model=HealthResponse)
async def health(req: Request) -> HealthResponse:
    uptime = round(time.time() - req.app.state.start_time, 1)
    checks: dict = {}
    try:
        resp = await req.app.state.ollama_client.get("/api/tags", timeout=2.0)
        resp.raise_for_status()
        checks["ollama"] = "ok"
    except Exception as e:
        checks["ollama"] = f"error:{e}"

    return HealthResponse(
        status="ok" if all(v == "ok" for v in checks.values()) else "degraded",
        uptime_s=uptime,
        version=os.environ.get("APP_VERSION", "1.0.0"),
        checks=checks,
    )
