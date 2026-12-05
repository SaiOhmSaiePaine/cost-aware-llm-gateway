"""Centralised, validated runtime configuration loaded from environment / `.env`.

Every URL, secret, threshold, timeout and price lives here so no module
contains hardcoded magic numbers.
"""
from functools import lru_cache
import sys

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Gateway settings. Field names map 1:1 to upper-case env vars."""

    model_config = SettingsConfigDict(
        env_file=None if "pytest" in sys.modules else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Service ---
    app_name: str = "Cost-Aware LLM Gateway"
    log_level: str = "INFO"

    # --- Redis semantic cache ---
    redis_url: str = "redis://localhost:6379/0"
    redis_socket_timeout_seconds: float = Field(default=0.5, gt=0)
    cache_index_name: str = "idx:llm_cache"
    cache_key_prefix: str = "cache:"
    cache_ttl_seconds: int = Field(default=86_400, gt=0)
    similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)

    # --- Embeddings (ONNX via FastEmbed) ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = Field(default=384, gt=0)
    embedding_cache_dir: str = ".cache/fastembed"

    # --- Complexity routing ---
    complexity_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    allow_model_override: bool = True

    # --- Local / fast model (Ollama / vLLM / Groq, OpenAI-compatible API) ---
    local_base_url: str = "http://localhost:11434/v1"
    local_api_key: SecretStr | None = None
    local_model: str = "llama3.2:1b"
    local_default_max_tokens: int | None = Field(default=512, ge=1, le=8192)
    local_timeout_seconds: float = Field(default=60.0, gt=0)
    local_max_concurrent: int = Field(default=4, ge=1)
    local_max_queue: int = Field(default=4, ge=0)

    # --- Cloud model (Google Gemini) ---
    gemini_api_key: SecretStr | None = None
    cloud_model: str = "gemini-3.5-flash-lite"
    cloud_timeout_seconds: float = Field(default=20.0, gt=0)
    cloud_max_concurrent: int = Field(default=8, ge=1)

    # --- Circuit breaker ---
    breaker_failure_threshold: int = Field(default=3, ge=1)
    breaker_recovery_timeout_seconds: float = Field(default=60.0, gt=0)

    # --- Auth, rate limit, and CORS ---
    api_keys: dict[str, str] = Field(default_factory=dict)
    admin_api_key: SecretStr | None = None
    user_rate_limit_rpm: int = Field(default=60, ge=1)
    user_rate_limit_burst: int = Field(default=20, ge=1)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    # Dev-only: honor the client's simulate_cloud_outage flag (otherwise anyone can bypass cache and flood local).
    allow_outage_simulation: bool = False

    # --- Cost ledger (USD per 1K tokens, with per-request fallback when usage is 0) ---
    cloud_cost_per_request_usd: float = Field(default=0.005, ge=0.0)
    local_cost_per_request_usd: float = Field(default=0.0, ge=0.0)
    cloud_input_cost_per_1k_tokens_usd: float = Field(default=0.0005, ge=0.0)
    cloud_output_cost_per_1k_tokens_usd: float = Field(default=0.0015, ge=0.0)
    local_cost_per_1k_tokens_usd: float = Field(default=0.0, ge=0.0)


    def cloud_token_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Price a cloud call by tokens, falling back to flat estimate when usage is 0."""
        if prompt_tokens == 0 and completion_tokens == 0:
            return self.cloud_cost_per_request_usd
        return round(
            (prompt_tokens * self.cloud_input_cost_per_1k_tokens_usd
             + completion_tokens * self.cloud_output_cost_per_1k_tokens_usd) / 1000.0,
            6,
        )


    def local_token_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Price a local call by tokens, falling back to flat estimate when usage is 0."""
        if prompt_tokens == 0 and completion_tokens == 0:
            return self.local_cost_per_request_usd
        return round((prompt_tokens + completion_tokens) * self.local_cost_per_1k_tokens_usd / 1000.0, 6)


@lru_cache
def get_settings() -> Settings:
    """Return a process-wide cached Settings instance."""
    return Settings()
