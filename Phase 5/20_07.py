# 20_07.py - Production Readiness Checklist (Module 20.7)
from pathlib import Path
import re

CHECKLIST = [
    # Security
    ("No hardcoded API keys", "Scan all .py files for 'sk-' and 'sk-ant-' patterns"),
    ("All secrets via environment variables", "Check os.environ usage, no direct string keys"),
    ("API key validation on all endpoints", "Every route uses Depends(verify_api_key)"),
    ("Rate limiting enabled", "RateLimiter attached to all public endpoints"),
    ("CORS origin whitelist set", "allow_origins is not ['*'] in production"),
    # Reliability
    ("Retry with exponential backoff", "LLM calls wrapped in retry decorator"),
    ("Timeout on all API calls", "httpx/ollama client has timeout set"),
    ("Circuit breaker for external deps", "Check for tenacity or similar"),
    ("Health endpoint returns 200", "GET /health returns {status: 'ok'}"),
    ("Graceful shutdown in lifespan", "Resources closed in lifespan yield block"),
    # Observability
    ("Structured JSON logging", "All loggers use JSONFormatter"),
    ("Request tracing", "trace_id propagated through all log entries"),
    ("Metrics endpoint", "GET /metrics returns request counts and latencies"),
    ("Error rates alerted", "Alert if error rate > 1% in any 5-minute window"),
    # Evaluation
    ("Baseline eval scores recorded", "baselines/eval_baseline.json exists"),
    ("Regression tests in CI", "pytest tests/eval/ runs on every PR"),
    ("Hallucination check enabled", "eval_hallucination called on sampled responses"),
    # Performance
    ("LLM clients are async", "Using AsyncClient / async Ollama calls"),
    ("Embeddings cached", "Identical texts not re-embedded"),
    ("Vector DB indices built", "HNSW indices not rebuilt on every query"),
    ("Response streaming enabled", "StreamingResponse used for chat endpoints"),
]


def run_automated_audit(backend_dir: Path) -> dict[str, bool]:
    """Audit otomatis kondisi aktual folder ai_backend sebelum deployment."""
    py_files = list((backend_dir / "src").rglob("*.py")) if (backend_dir / "src").exists() else []
    all_code = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in py_files)

    has_hardcoded_secret = bool(re.search(r"['\"](sk-|sk-ant-)[A-Za-z0-9_-]{10,}['\"]", all_code))
    return {
        "No hardcoded API keys": not has_hardcoded_secret,
        "All secrets via environment variables": "os.environ" in all_code or "BaseSettings" in all_code,
        "API key validation on all endpoints": "verify_api_key" in all_code,
        "Rate limiting enabled": "RateLimiter" in all_code,
        "Timeout on all API calls": "Timeout(" in all_code or "timeout=" in all_code,
        "Health endpoint returns 200": '"/health"' in all_code,
        "Graceful shutdown in lifespan": "aclose()" in all_code,
        "Structured JSON logging": "JSONFormatter" in all_code,
        "Request tracing": "trace_id" in all_code,
        "Metrics endpoint": '"/metrics"' in all_code,
        "Baseline eval scores recorded": (backend_dir / "baselines" / "eval_baseline.json").exists(),
        "Hallucination check enabled": "eval_hallucination" in all_code,
        "LLM clients are async": "AsyncClient" in all_code,
        "Vector DB indices built": "hnsw:space" in all_code,
        "Response streaming enabled": "StreamingResponse" in all_code,
    }


def print_checklist() -> None:
    backend_dir = Path(__file__).resolve().parent / "ai_backend"
    audit_results = run_automated_audit(backend_dir)

    print("=" * 68)
    print("PRODUCTION READINESS CHECKLIST (MODULE 20.7)")
    print("=" * 68)
    passed_count = 0
    for i, (item, detail) in enumerate(CHECKLIST, 1):
        status = audit_results.get(item)
        if status is True:
            mark = "x"
            passed_count += 1
        elif status is False:
            mark = "!"
        else:
            mark = " "
        print(f" [{mark}] {i:02d}. {item}")
        print(f"       -> {detail}")
    print("=" * 68)
    print(f" Total checks: {len(CHECKLIST)} | Verified automatically in ai_backend: {passed_count}")


if __name__ == "__main__":
    print_checklist()
