"""Environment-based configuration. Secrets come only from the environment / backend/.env (never committed)."""
from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", populate_by_name=True)

    # --- AI engine (Google Gemini) ---
    gemini_api_key: str = Field(default="", validation_alias=AliasChoices("GEMINI_API_KEY", "gemini_api_key"))
    # Verified 2026-12-13 (docs/research/API_EVALUATION.md): 2.0 shut down, 2.5-flash deprecated.
    gemini_model: str = "gemini-3.8-flash"
    gemini_fallback_models: str = "gemini-3.6-flash,gemini-3.5-flash-lite"
    # Google Search grounding is NOT available on the Gemini free tier -> off by default; enable on a paid key.
    gemini_grounding: bool = False

    # --- Evidence providers ---
    factcheck_api_key: str = Field(default="", validation_alias=AliasChoices("FACTCHECK_API_KEY", "GOOGLE_API_KEY", "factcheck_api_key"))
    tavily_api_key: str = ""
    enable_google_news_rss: bool = True
    enable_wikipedia: bool = True
    # Wikimedia's User-Agent policy requires real operator contact info (URL or email); Wikipedia is skipped without it.
    wikimedia_contact: str = ""

    # --- Database (MongoDB Atlas) ---
    mongodb_uri: str = ""
    mongodb_db: str = "sachcheck"
    local_store_path: str = "data/investigations.json"  # dev fallback only when MONGODB_URI is unset/unreachable

    # --- NLP ---
    enable_embeddings: bool = True
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # --- Limits & security ---
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    rate_limit_per_minute: int = 20
    max_text_chars: int = 6000
    max_upload_bytes: int = 5 * 1024 * 1024
    max_claims: int = 5
    max_evidence_per_claim: int = 8
    http_timeout_seconds: float = 12.0

    @property
    def gemini_models(self) -> list[str]:
        models = [self.gemini_model] + [m.strip() for m in self.gemini_fallback_models.split(",")]
        return [m for i, m in enumerate(models) if m and m not in models[:i]]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
