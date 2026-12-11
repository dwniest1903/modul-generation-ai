from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=10_000)
    session_id: str = Field(default="default", max_length=128)
    model: str = Field(default="qwen2.5:1.5b")


class QueryResponse(BaseModel):
    answer: str
    tool_calls: list[dict]
    iterations: int
    session_id: str
    latency_ms: float
