from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _as_int(value: str | None, default: int) -> int:
    try:
        return int(value) if value is not None else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    environment: str
    host: str
    port: int
    store_dir: Path
    upload_dir: Path
    max_upload_bytes: int
    max_files_per_request: int
    default_top_k: int
    max_top_k: int
    min_relevance_score: float
    use_openai: bool
    openai_chat_model: str
    openai_embedding_model: str
    cors_origins: tuple[str, ...]

    @classmethod
    def from_env(cls) -> "Settings":
        origins = tuple(
            item.strip()
            for item in os.getenv("CORS_ORIGINS", "http://127.0.0.1:7860,http://localhost:7860").split(",")
            if item.strip()
        )
        settings = cls(
            environment=os.getenv("APP_ENV", "development"),
            host=os.getenv("HOST", "127.0.0.1"),
            port=_as_int(os.getenv("PORT"), 8000),
            store_dir=Path(os.getenv("RAG_STORE_DIR", "./storage")),
            upload_dir=Path(os.getenv("RAG_UPLOAD_DIR", "./uploads")),
            max_upload_bytes=_as_int(os.getenv("MAX_UPLOAD_BYTES"), 10 * 1024 * 1024),
            max_files_per_request=_as_int(os.getenv("MAX_FILES_PER_REQUEST"), 5),
            default_top_k=_as_int(os.getenv("DEFAULT_TOP_K"), 4),
            max_top_k=_as_int(os.getenv("MAX_TOP_K"), 10),
            min_relevance_score=float(os.getenv("MIN_RELEVANCE_SCORE", "0.03")),
            use_openai=_as_bool(os.getenv("USE_OPENAI"), False),
            openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            cors_origins=origins,
        )
        settings.store_dir.mkdir(parents=True, exist_ok=True)
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        return settings


settings = Settings.from_env()
