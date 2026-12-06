"""Central application settings for the project foundation."""

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse


def _environment_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer; received {value!r}") from error


def _environment_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number; received {value!r}") from error


@dataclass(frozen=True, slots=True)
class Settings:
    """Environment-aware settings and canonical project data paths."""

    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[1]
    )
    app_env: str = field(
        default_factory=lambda: os.getenv("APP_ENV", "development")
    )
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper()
    )
    chunk_size: int = field(
        default_factory=lambda: _environment_int("CHUNK_SIZE", 500)
    )
    chunk_overlap: int = field(
        default_factory=lambda: _environment_int("CHUNK_OVERLAP", 100)
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    retrieval_top_k: int = field(
        default_factory=lambda: _environment_int("RETRIEVAL_TOP_K", 5)
    )
    similarity_threshold: float = field(
        default_factory=lambda: _environment_float("SIMILARITY_THRESHOLD", 0.60)
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2:latest")
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        ).rstrip("/")
    )

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be greater than zero")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE")
        if self.retrieval_top_k <= 0:
            raise ValueError("RETRIEVAL_TOP_K must be greater than zero")
        if not -1.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("SIMILARITY_THRESHOLD must be between -1 and 1")
        if not self.embedding_model.strip():
            raise ValueError("EMBEDDING_MODEL must not be empty")
        if not self.ollama_model.strip():
            raise ValueError("OLLAMA_MODEL must not be empty")
        parsed_url = urlparse(self.ollama_base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("OLLAMA_BASE_URL must be an absolute HTTP or HTTPS URL")
        if self.log_level not in logging.getLevelNamesMapping():
            raise ValueError(f"LOG_LEVEL is not a recognized logging level: {self.log_level}")

    @property
    def raw_documents_dir(self) -> Path:
        """Return the directory reserved for raw source documents."""
        return self.project_root / "data" / "raw" / "documents"

    @property
    def raw_data_dir(self) -> Path:
        """Return the product-document source directory."""
        return self.project_root / "data" / "raw"

    @property
    def faq_data_dir(self) -> Path:
        """Return the FAQ source directory."""
        return self.project_root / "data" / "faqs"

    @property
    def processed_data_dir(self) -> Path:
        """Return the directory reserved for processed corpus data."""
        return self.project_root / "data" / "processed"

    @property
    def evaluation_data_dir(self) -> Path:
        """Return the directory containing evaluation data and its schema."""
        return self.project_root / "data" / "evaluation"

    @property
    def artifacts_dir(self) -> Path:
        """Return the directory reserved for generated artifacts."""
        return self.project_root / "artifacts"

    @property
    def faiss_index_dir(self) -> Path:
        """Return the directory containing the persisted FAISS index."""
        return self.artifacts_dir / "faiss"

    @property
    def threshold_evaluation_dir(self) -> Path:
        """Return the directory containing threshold evaluation outputs."""
        return self.artifacts_dir / "evaluation"


settings = Settings()
