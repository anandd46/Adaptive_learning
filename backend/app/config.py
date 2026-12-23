"""
Application configuration using pydantic-settings.
All settings are loaded from environment variables / .env file.
"""
from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration object. All values come from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=('settings_',),
    )

    # ─── Application ──────────────────────────────────────────
    app_env: Literal["development", "staging", "production"] = "development"
    app_name: str = "Adaptive Learning Platform"
    app_version: str = "1.0.0"
    debug: bool = True

    @field_validator("debug", mode="before")
    @classmethod
    def parse_debug(cls, v: object) -> bool:
        """Allow DEBUG=release or other non-bool system env vars to default to True in dev."""
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.lower() in ("1", "true", "yes", "on")
        return bool(v)
    secret_key: str = "CHANGE_ME_generate_with_secrets_token_hex_32"

    # ─── Database ─────────────────────────────────────────────
    database_url: str = (
        "postgresql+psycopg2://postgres:1234@localhost:5432/adaptive_learning"
    )
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "adaptive_learning"
    postgres_user: str = "postgres"
    postgres_password: str = "1234"

    # ─── JWT Auth ─────────────────────────────────────────────
    jwt_secret_key: str = "CHANGE_ME_generate_with_secrets_token_hex_64"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 30
    jwt_refresh_token_expire_days: int = 7

    # ─── LLM Provider ─────────────────────────────────────────
    llm_provider: Literal["google", "openai", "local"] = "google"
    google_api_key: str = ""
    gemini_api_key: str = ""   # alias — also accepted as GEMINI_API_KEY in .env
    google_model: str = "gemini-3.5-flash"

    @property
    def effective_google_api_key(self) -> str:
        """Return GOOGLE_API_KEY, falling back to GEMINI_API_KEY."""
        return (self.google_api_key or self.gemini_api_key).strip()
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    llm_max_tokens: int = 2048
    llm_temperature: float = 0.7
    llm_timeout_seconds: int = 30
    llm_max_conversation_messages: int = 20   # max messages kept in context window
    llm_max_user_message_length: int = 4000   # max chars per user turn

    # ─── RAG & Vector Store ───────────────────────────────────
    vector_store: Literal["chromadb", "pgvector"] = "chromadb"
    chroma_persist_dir: str = "./rag/chroma_db"
    chroma_collection_prefix: str = "alp"
    embedding_model: str = "models/gemini-embedding-001"
    embedding_provider: str = "google"

    # ─── RAG Pipeline parameters (engineering defaults) ───────
    rag_chunk_size: int = 800            # target chars per chunk
    rag_chunk_overlap: int = 120         # overlap chars between chunks
    rag_top_k: int = 5                   # max retrieval candidates
    rag_min_relevance_score: float = 0.70 # minimum similarity threshold
    rag_max_context_chunks: int = 6      # max chunks passed to LLM
    rag_max_file_size_mb: int = 20       # maximum upload file size

    # ─── ML Pipeline ──────────────────────────────────────────
    model_store_dir: str = "./models"
    random_seed: int = 42
    ml_train_test_split: float = 0.2
    ml_validation_split: float = 0.1

    # ─── Rate Limiting ────────────────────────────────────────
    rate_limit_per_minute: int = 60
    llm_rate_limit_per_minute: int = 10

    # ─── CORS ─────────────────────────────────────────────────
    allowed_origins: str = "http://localhost:5173,http://localhost:3000"

    @property
    def allowed_origins_list(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",")]

    # ─── Logging ──────────────────────────────────────────────
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"

    # ─── Adaptive Engine ──────────────────────────────────────
    # Mastery thresholds
    mastery_beginner_threshold: float = 0.35
    mastery_intermediate_threshold: float = 0.65
    mastery_advanced_threshold: float = 0.85

    # Recommendation weights (must sum to 1.0)
    rec_weight_gap_score: float = 0.25
    rec_weight_mastery_deficit: float = 0.20
    rec_weight_accuracy_deficit: float = 0.20
    rec_weight_prereq_readiness: float = 0.15
    rec_weight_engagement: float = 0.10
    rec_weight_ml_confidence: float = 0.10

    # Recommendation limits
    adaptive_max_recommendations: int = 10
    adaptive_max_plan_items: int = 8

    @field_validator("rec_weight_gap_score")
    @classmethod
    def validate_weights(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("Weight must be between 0 and 1")
        return v

    # ─── Explainability ───────────────────────────────────────
    explainability_enabled: bool = True
    explainability_shap_enabled: bool = True      # use SHAP when shap package is installed
    explainability_lime_enabled: bool = False     # LIME disabled by default
    explainability_cache_enabled: bool = False    # no Redis; on-demand only
    explainability_top_features: int = 5          # max features in explanation
    explainability_llm_rephrase_enabled: bool = False  # optional LLM rephrasing off by default


    # ─── Knowledge Graph (Phase 9) ────────────────────────────────────────
    # CONFIGURABLE ENGINEERING DEFAULTS — NOT research-validated thresholds.
    knowledge_graph_enabled: bool = True
    # Safety limits for traversal — server-side hard caps
    knowledge_graph_max_depth: int = 5
    knowledge_graph_max_nodes: int = 100
    # Default prerequisite mastery threshold per edge (overridable per-edge)
    knowledge_graph_default_prereq_threshold: float = 0.60
    # Readiness score above this → READY
    knowledge_graph_readiness_threshold: float = 0.80

    # ─── Research & Pilot Mode (Phase 13) ─────────────────────────────────
    research_data_collection_enabled: bool = False
    pilot_mode: bool = False

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


    @property
    def is_development(self) -> bool:
        return self.app_env == "development"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
