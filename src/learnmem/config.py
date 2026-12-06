"""Environment-based configuration. Every field can be set as ``MEM_<FIELD>``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MEM_", env_file=".env", extra="ignore")

    data_dir: Path = Path("var")
    jwt_secret: SecretStr = SecretStr("")
    token_ttl_s: int = Field(3600, ge=60, le=86400)

    llm_provider: Literal["openai-compatible", "anthropic", "mock"] = "mock"
    llm_model: str = ""
    llm_base_url: str = "http://127.0.0.1:8080/v1"
    llm_api_key: SecretStr = SecretStr("")
    max_tokens: int = Field(400, ge=64)
    request_timeout_s: float = Field(120, gt=0)
    max_retries: int = Field(2, ge=0, le=5)
    max_model_calls_per_turn: int = Field(3, ge=2)

    embedder: Literal["minilm", "hashing"] = "minilm"
    top_k: int = Field(4, ge=1, le=20)
    min_score: float = Field(0.35, ge=0, le=1, description="cosine similarity to retrieve")
    max_standing: int = Field(4, ge=0, description="preferences and goals always in context")
    max_memories_per_user: int = Field(100, ge=1)
    session_turns: int = Field(6, ge=0, description="recent turns kept in the prompt")
    session_ttl_s: int = Field(86400, ge=60, description="unfinished sessions are erased after")
    cache_ttl_s: float = Field(60, ge=0)
