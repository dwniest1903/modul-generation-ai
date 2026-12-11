import asyncio
import time
import httpx


def sync_task(task_id: int) -> dict:
    """Simulasi panggilan HTTP sinkron (memblokir thread satu per satu)."""
    with httpx.Client(timeout=10.0) as client:
        resp = client.get("http://127.0.0.1:8000/health")
        return {"id": task_id, "status": resp.status_code}


async def async_task(client: httpx.AsyncClient, task_id: int) -> dict:
    """Panggilan HTTP asinkron (berjalan bersamaan / non-blocking)."""
    resp = await client.get("http://127.0.0.1:8000/health")
    return {"id": task_id, "status": resp.status_code}


async def benchmark_sync_vs_async():
    total_requests = 10

    print(f"=== Benchmark 19.1: {total_requests} Request ke Backend Lokal ===")

    # 1. Uji Synchronous (Berurutan / Blocking)
    t0 = time.perf_counter()
    sync_results = [sync_task(i) for i in range(total_requests)]
    sync_duration = (time.perf_counter() - t0) * 1000
    print(f"1. Synchronous (def)       : {sync_duration:.2f} ms ({len(sync_results)} sukses)")

    # 2. Uji Asynchronous (Bersamaan / Non-blocking)
    t1 = time.perf_counter()
    async with httpx.AsyncClient(timeout=10.0) as client:
        async_results = await asyncio.gather(
            *(async_task(client, i) for i in range(total_requests))
        )
    async_duration = (time.perf_counter() - t1) * 1000
    print(f"2. Asynchronous (async def): {async_duration:.2f} ms ({len(async_results)} sukses)")

    speedup = sync_duration / async_duration if async_duration > 0 else 0
    print(f"\nKesimpulan: Async lebih cepat {speedup:.2f}x untuk I/O concurrent!")


if __name__ == "__main__":
    asyncio.run(benchmark_sync_vs_async())
