import asyncio
from collections import defaultdict
from pathlib import Path
import sqlite3
import time
from fastapi import HTTPException

DB_PATH = Path(__file__).resolve().parents[2] / "interactions.db"


def log_to_db(
    session_id: str,
    query: str,
    response: str,
    tokens: int,
    latency_ms: float,
) -> None:
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        "CREATE TABLE IF NOT EXISTS logs ("
        "session_id TEXT, query TEXT, response TEXT, tokens INT, latency_ms REAL, ts REAL)"
    )
    conn.execute(
        "INSERT INTO logs VALUES (?,?,?,?,?,?)",
        (session_id, query, response[:500], tokens, latency_ms, time.time()),
    )
    conn.commit()
    conn.close()


class RateLimiter:
    def __init__(self, requests_per_minute: int = 60):
        self.rpm = requests_per_minute
        self._buckets: dict[str, list[float]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def check(self, key: str) -> None:
        async with self._lock:
            now = time.time()
            window = now - 60.0
            self._buckets[key] = [t for t in self._buckets[key] if t > window]
            if len(self._buckets[key]) >= self.rpm:
                oldest = self._buckets[key][0]
                retry_in = round(60.0 - (now - oldest), 1)
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded. Retry after {retry_in}s.",
                    headers={"Retry-After": str(retry_in)},
                )
            self._buckets[key].append(now)
