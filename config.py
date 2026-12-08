import os
import secrets
from pathlib import Path
from typing import List, Any, Union
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _get_or_create_persistent_secret() -> str:
    """
    Ensure a consistent, cryptographically strong secret key is used across
    multiple worker processes and server restarts.
    """
    env_secret = os.getenv("SECRET_KEY", "").strip()
    if env_secret and env_secret not in ("your_strong_random_secret_key", "your_secret_key_here"):
        return env_secret

    secret_file = Path("data/.session_secret")
    if not secret_file.parent.exists():
        secret_file = Path(".session_secret")

    try:
        if secret_file.exists():
            key = secret_file.read_text(encoding="utf-8").strip()
            if key and len(key) >= 32:
                return key
        new_key = secrets.token_hex(32)
        try:
            secret_file.parent.mkdir(parents=True, exist_ok=True)
            secret_file.write_text(new_key, encoding="utf-8")
        except Exception:
            pass
        return new_key
    except Exception:
        return secrets.token_hex(32)


class Settings(BaseSettings):
    """
    Central configuration for PerfusionGPT backend.
    All settings can be overridden via environment variables or .env file.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    # Application Info
    APP_NAME: str = "PerfusionGPT"
    APP_VERSION: str = "1.0.0"
    API_PREFIX: str = "/api/v1"
    DEBUG: bool = False

    @field_validator("DEBUG", mode="before")
    @classmethod
    def parse_debug(cls, v: Any) -> bool:
        """Safely parse boolean even if system environment has DEBUG='release' or similar."""
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(v)
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes", "on", "debug", "dev")
        return False

    # LLM Provider Configuration
    PRIMARY_LLM_PROVIDER: str = Field(
        default="groq",
        description="Primary LLM provider to use: 'gemini' or 'groq'. Falls back automatically to the other provider on failure."
    )

    @field_validator("PRIMARY_LLM_PROVIDER", mode="before")
    @classmethod
    def normalize_primary_llm_provider(cls, v: Any) -> str:
        if isinstance(v, str) and v.strip():
            return v.strip().lower()
        return "groq"

    # Google Gemini Configuration (Primary LLM)
    GEMINI_API_KEY: str = Field(
        default="",
        description="API Key for Google Gemini (can also be read from GOOGLE_API_KEY)"
    )
    GEMINI_MODEL: str = Field(
        default="gemini-3.5-flash",
        description="Primary Google Gemini model (e.g. gemini-3.5-flash, gemini-3.5-flash-lite, gemini-2.5-pro)"
    )
    GEMINI_TEMPERATURE: float = Field(default=0.1, ge=0.0, le=2.0)
    GEMINI_MAX_TOKENS: int = Field(default=4096, ge=1, le=16384)
    GEMINI_REQUEST_TIMEOUT: float = Field(default=60.0, ge=1.0)

    # Dedicated Secret Key for Session Signing (stable and persistent across restarts/workers)
    SECRET_KEY: str = Field(
        default_factory=_get_or_create_persistent_secret,
        description="Dedicated persistent secret key for session HMAC signing"
    )

    @field_validator("SECRET_KEY", mode="before")
    @classmethod
    def resolve_secret_key(cls, v: Any) -> str:
        """Ensure a non-empty, cryptographically secure persistent secret key is always present."""
        if isinstance(v, str) and v.strip():
            key = v.strip()
            if len(key) < 32 or key in ("your_strong_random_secret_key", "your_secret_key_here"):
                raise ValueError("SECRET_KEY must be a private random value of at least 32 characters.")
            return key
        return _get_or_create_persistent_secret()

    ADMIN_BOOTSTRAP_EMAIL: str = ""
    ADMIN_BOOTSTRAP_PASSWORD_HASH: str = ""
    PDF_OCR_LANG: str = ""

    # Administrative users authorized for credential updates and index rebuilds
    ADMIN_EMAILS: List[str] = Field(
        default_factory=list,
        description="Institutional administrator emails authorized to configure auth and rebuild indices"
    )

    @field_validator("ADMIN_EMAILS", mode="before")
    @classmethod
    def parse_admin_emails(cls, v: Any) -> List[str]:
        if isinstance(v, str):
            import re
            return [e.strip().lower() for e in re.split(r"[,;\s]+", v) if e.strip()]
        if isinstance(v, (list, tuple, set)):
            return [str(e).strip().lower() for e in v if str(e).strip()]
        return []

    SMTP_HOST: str = ""
    SMTP_PORT: int = 587
    SMTP_USERNAME: str = ""
    SMTP_PASSWORD: str = ""
    SMTP_FROM: str = ""
    AI_REQUESTS_PER_MINUTE: int = Field(default=12, ge=1)
    AI_TOTAL_REQUESTS_PER_MINUTE: int = Field(default=120, ge=1)

    # Frontend URL for OAuth Redirects (e.g. https://your-domain.vercel.app)
    FRONTEND_URL: str = Field(default="", description="Public frontend URL for OAuth callback redirects")

    @field_validator("GEMINI_API_KEY", mode="before")
    @classmethod
    def resolve_gemini_api_key(cls, v: Any) -> str:
        """Resolve GEMINI_API_KEY from environment, falling back to GOOGLE_API_KEY if needed."""
        if isinstance(v, str) and v.strip() and v.strip() != "your_gemini_api_key_here":
            return v.strip()
        google_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if google_key and google_key != "your_gemini_api_key_here":
            return google_key
        return (v or "").strip() if isinstance(v, str) else ""

    # Groq API Configuration (Fallback / Alternative Provider)
    GROQ_API_KEY: str = Field(default="", description="API Key for Groq cloud API")
    GROQ_BACKUP_API_KEY: str = Field(default="", description="Backup Groq credential for authentication failures")
    GROQ_MODEL: str = Field(
        default="llama-3.1-8b-instant",
        description="Supported Groq chat model (e.g., llama-3.1-8b-instant, openai/gpt-oss-20b, llama-3.3-70b-versatile)"
    )
    GROQ_TEMPERATURE: float = Field(default=0.1, ge=0.0, le=2.0)
    GROQ_MAX_TOKENS: int = Field(default=4096, ge=1, le=16384)
    GROQ_REQUEST_TIMEOUT: float = Field(default=60.0, ge=1.0)

    # Google OAuth 2.0 Authentication
    GOOGLE_CLIENT_ID: str = Field(default="", description="Google Cloud OAuth 2.0 Web Client ID")
    GOOGLE_REDIRECT_URI: str = ""
    GOOGLE_CLIENT_SECRET: str = Field(default="", description="Google Cloud OAuth 2.0 Web Client Secret")

    # Supabase Authentication Configuration
    SUPABASE_URL: str = Field(default="", description="Supabase project URL (e.g. https://xyzcompany.supabase.co)")
    SUPABASE_ANON_KEY: str = Field(default="", description="Supabase publishable/anon API key")
    SUPABASE_SERVICE_ROLE_KEY: str = Field(default="", description="Supabase service role secret API key (optional)")

    # Embedding Configuration (BAAI/bge-small-en-v1.5)
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DEVICE: str = "cpu"
    EMBEDDING_BATCH_SIZE: int = 1
    EMBEDDING_DIMENSION: int = 384

    # Document Ingestion & Chunking
    MAX_UPLOAD_SIZE_MB: int = 50
    CHUNK_SIZE: int = Field(default=500, description="Target chunk size in approximate tokens/words")
    CHUNK_OVERLAP: int = Field(default=80, description="Overlap between consecutive chunks in tokens/words")
    LOW_TEXT_PAGE_THRESHOLD: int = 40  # Characters below which a page is considered low-text
    OCR_PAGE_RATIO_WARNING: float = 0.5  # If >50% pages have low text, trigger OCR warning

    # Retrieval Configuration
    TOP_K_SEMANTIC: int = 15
    TOP_K_BM25: int = 15
    TOP_K_FINAL: int = 5
    RRF_K: int = 60  # Reciprocal Rank Fusion constant
    MIN_RRF_SCORE_THRESHOLD: float = 0.005  # Threshold below which evidence is flagged insufficient
    MIN_SEMANTIC_SCORE: float = Field(default=0.65, ge=0, le=1)

    # Reranking Configuration
    RERANKING_ENABLED: bool = False
    RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # CORS Configuration
    CORS_ORIGINS: Union[List[str], str] = ["*"]
    CORS_ALLOW_CREDENTIALS: bool = False
    CORS_ALLOW_METHODS: Union[List[str], str] = ["*"]
    CORS_ALLOW_HEADERS: Union[List[str], str] = ["*"]

    @field_validator("CORS_ORIGINS", "CORS_ALLOW_METHODS", "CORS_ALLOW_HEADERS", mode="after")
    @classmethod
    def parse_cors_origins(cls, v: Any) -> List[str]:
        """Safely parse wildcard (*), comma-separated, or JSON list of origins from environment variables."""
        if isinstance(v, str):
            v = v.strip()
            if v.startswith("[") and v.endswith("]"):
                import json
                try:
                    return json.loads(v)
                except Exception:
                    pass
            return [origin.strip() for origin in v.split(",") if origin.strip()]
        if isinstance(v, list):
            return v
        return ["*"]

    # PostgreSQL Database Configuration
    DATABASE_URL: str = Field(
        default="",
        description="PostgreSQL connection string (e.g. postgresql://user:pass@ep-xyz.aws.neon.tech/neondb?sslmode=require)"
    )
    DATABASE_ECHO: bool = False

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def normalize_database_url(cls, v: Any) -> str:
        """Normalize legacy postgres:// prefix to standard postgresql:// for SQLAlchemy."""
        if isinstance(v, str):
            v = v.strip()
            if v.startswith("postgres://"):
                v = "postgresql://" + v[len("postgres://"):]
        return v or ""
    BASE_DATA_DIR: Path = Path("data")
    DOCUMENTS_DIR: Path = Path("data/documents")
    INDICES_DIR: Path = Path("data/indices")
    METADATA_FILE: Path = Path("data/metadata.json")

    def ensure_directories(self) -> None:
        """Create necessary data storage directories if they do not exist."""
        self.BASE_DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        self.INDICES_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()

