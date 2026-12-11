from fastapi import APIRouter, Query
from src.utils.observability_store import cost_tracker, hallucination_monitor

router = APIRouter()


@router.get("/monitoring/hallucination-rate", tags=["monitoring"])
async def get_hallucination_rate() -> dict:
    """Exercise 3: Return 7-day rolling hallucination rate from SQLite samples."""
    return hallucination_monitor.get_7day_rolling_rate()


@router.get("/analytics/cost", tags=["analytics"])
async def get_session_cost(session_id: str = Query(..., min_length=1)) -> dict:
    """Exercise 4a: Return total LLM cost and token counts for a specific session_id."""
    return cost_tracker.get_session_cost(session_id)


@router.get("/analytics/cost/daily", tags=["analytics"])
async def get_daily_costs() -> dict:
    """Exercise 4b: Return per-day LLM cost totals for the last 30 days."""
    daily = cost_tracker.get_daily_costs(days=30)
    return {
        "window_days": 30,
        "days_recorded": len(daily),
        "daily": daily,
    }
