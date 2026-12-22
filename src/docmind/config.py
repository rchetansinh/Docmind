"""Central configuration. Everything is overridable via env vars (12-factor)."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCMIND_", env_file=".env", extra="ignore")

    # LLM
    llm_provider: Literal["ollama", "huggingface", "anthropic"] = "ollama"
    llm_model: str = "llama3.2"
    llm_temperature: float = 0.0
    ollama_base_url: str = "http://127.0.0.1:11434"
    hf_api_token: str | None = None  # for provider=huggingface
    anthropic_api_key: str | None = None  # for provider=anthropic

    # Embeddings / vector store
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_dir: str = "./data/chroma"
    collection: str = "docmind"

    # Chunking / retrieval
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4

    # API
    api_key: str | None = None  # if set, clients must send X-API-Key
    max_upload_mb: int = 10
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
