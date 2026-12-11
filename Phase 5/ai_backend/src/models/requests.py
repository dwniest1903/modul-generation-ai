from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=100_000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1, max_length=100)
    model: str = Field(default="qwen2.5:1.5b")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    system_prompt: Optional[str] = Field(default=None, max_length=10_000)
    stream: bool = False
    session_id: Optional[str] = Field(default=None, max_length=128)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        allowed = {
            "qwen2.5:1.5b",
            "qwen2.5",
            "qwen2.5:7b",
            "llama3.2",
            "gemma2:2b",
        }
        if v not in allowed:
            raise ValueError(f"Model must be one of {allowed}")
        return v


class RAGIndexRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    metadata: Optional[dict] = None


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=5000)
    collection_name: str = Field(default="default")
    k: int = Field(default=5, ge=1, le=20)
    use_reranking: bool = False
    metadata_filter: Optional[dict] = None
    model: str = Field(default="qwen2.5:1.5b")


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)
    model: str = Field(default="nomic-embed-text")
