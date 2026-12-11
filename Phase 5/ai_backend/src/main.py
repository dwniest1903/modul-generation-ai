from contextlib import asynccontextmanager
import logging
import time
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import httpx
from prometheus_fastapi_instrumentator import Instrumentator
from src.config import settings
from src.middleware.logging import configure_logging, log_requests
from src.routers import chat, health, monitoring, rag

configure_logging("INFO")
logger = logging.getLogger("ai_backend")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ollama_client = httpx.AsyncClient(
        base_url=settings.ollama_base_url,
        timeout=httpx.Timeout(120.0, connect=5.0),
    )
    app.state.start_time = time.time()
    app.state.requests_total = 0
    app.state.requests_errored = 0
    app.state.tokens_total = 0
    logger.info("Application started", extra={"ollama_url": settings.ollama_base_url})
    yield
    await app.state.ollama_client.aclose()
    logger.info("Application shut down")


app = FastAPI(
    title="GenAI Backend API",
    version="1.0.0",
    description="Production API for local Ollama-powered features",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.middleware("http")(log_requests)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error", extra={"method": request.method, "path": request.url.path})
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


app.include_router(health.router, tags=["ops"])
app.include_router(chat.router, prefix="/v1", tags=["chat"])
app.include_router(rag.router, prefix="/v1", tags=["rag"])
app.include_router(monitoring.router)

Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)


@app.get("/", include_in_schema=False)
async def root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/docs")
