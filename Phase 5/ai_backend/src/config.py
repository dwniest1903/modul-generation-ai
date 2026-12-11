from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ollama_base_url: str = "http://localhost:11434"
    default_chat_model: str = "qwen2.5:1.5b"
    default_embed_model: str = "nomic-embed-text"
    allowed_origins: list[str] = ["*"]

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
