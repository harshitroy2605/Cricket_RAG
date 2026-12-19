"""Central configuration.

Why one settings object?
- Every path, model name and threshold lives in one place (the chess project's config.py
  did the same job, but with hard-coded constants).
- Values come from environment variables / .env, so the same code runs locally,
  in Docker and on Azure without edits. This is the "12-factor app" config rule.
- pydantic validates types at startup, so a typo in .env fails fast instead of mid-request.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_prefix="TU_",  # every variable is TU_<NAME>, so it never clashes with other tools
        extra="ignore",
    )

    # --- environment ---
    env: str = Field("dev", description="dev | test | prod")
    log_level: str = "INFO"

    # --- paths ---
    data_dir: Path = PROJECT_ROOT / "data"

    # --- retrieval (Phases 3-4) ---
    qdrant_url: str = "http://localhost:6333"
    # Production reads a copy of the index from disk inside the container (no Qdrant server),
    # made by scripts/export_index.py. When set, it is used instead of qdrant_url.
    qdrant_path: Path | None = None
    dense_model: str = "BAAI/bge-small-en-v1.5"  # 384-dim, max 512 tokens, runs on CPU
    sparse_model: str = "Qdrant/bm25"  # keyword (BM25) vectors for hybrid search

    # --- LLM (Phase 5) ---
    groq_api_key: SecretStr | None = None  # SecretStr keeps the key out of logs and reprs
    llm_model: str = "openai/gpt-oss-120b"
    llm_reasoning_effort: str = "medium"  # gpt-oss: low | medium | high (speed vs care)
    llm_timeout_s: float = 60.0
    judge_model: str = "qwen/qwen3.8-27b"  # a different model family from the answer model
    judge_reasoning_effort: str | None = None  # sent to the provider only when set
    pipeline_config: Path = PROJECT_ROOT / "config" / "pipeline.yml"

    # --- serving (Phase 7) ---
    api_key: SecretStr | None = None  # required in X-API-Key for POST /ask when set
    daily_answer_cap: int = 60  # answers per day the bot may spend (Groq free tier: 100/day)
    answers_per_user_per_hour: int = 10
    # WhatsApp Cloud API (Meta App Dashboard > WhatsApp > API Setup)
    whatsapp_token: SecretStr | None = None
    whatsapp_phone_number_id: str | None = None
    whatsapp_verify_token: SecretStr | None = (
        None  # any secret string; typed into Meta's webhook form
    )
    whatsapp_app_secret: SecretStr | None = None  # Meta App Dashboard > App settings > Basic
    graph_api_version: str = "v23.0"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def rules_dir(self) -> Path:
        return self.data_dir / "rules"


@lru_cache
def get_settings() -> Settings:
    """Cached so the whole app shares one Settings instance (and .env is read once)."""
    return Settings()
