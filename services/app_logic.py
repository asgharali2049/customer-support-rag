"""Streamlit-independent helpers for application status and source links."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TypedDict
from urllib.error import URLError
from urllib.request import urlopen

from config.settings import Settings, settings
from retrieval.index import load_vector_store

logger = logging.getLogger(__name__)


class SystemStatus(TypedDict):
    embedding_model: str
    ollama_model: str
    top_k: int
    similarity_threshold: float
    indexed_chunks: int | None
    index_status: str
    ollama_available: bool
    ollama_model_available: bool
    ollama_status: str


def get_system_status(
    app_settings: Settings = settings,
    *,
    ollama_timeout: float = 2.0,
) -> SystemStatus:
    """Return configured values and live index/Ollama availability."""
    try:
        store = load_vector_store(
            app_settings.project_root, app_settings.embedding_model
        )
        indexed_chunks: int | None = store.index.ntotal
        index_status = "ready"
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        logger.warning("FAISS index unavailable: %s", error)
        indexed_chunks = None
        index_status = str(error)

    ollama_available = False
    ollama_model_available = False
    try:
        with urlopen(
            f"{app_settings.ollama_base_url}/api/tags", timeout=ollama_timeout
        ) as response:
            data = json.loads(response.read().decode("utf-8"))
        models = data.get("models", [])
        if not isinstance(models, list):
            raise ValueError("Ollama /api/tags response has invalid models list")
        installed_models = {
            model.get("name")
            for model in models
            if isinstance(model, dict) and isinstance(model.get("name"), str)
        }
        ollama_available = True
        ollama_model_available = app_settings.ollama_model in installed_models
        ollama_status = (
            "available"
            if ollama_model_available
            else f"running, but configured model {app_settings.ollama_model!r} is not installed"
        )
    except (URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError) as error:
        ollama_status = f"unavailable: {error}"

    return {
        "embedding_model": app_settings.embedding_model,
        "ollama_model": app_settings.ollama_model,
        "top_k": app_settings.retrieval_top_k,
        "similarity_threshold": app_settings.similarity_threshold,
        "indexed_chunks": indexed_chunks,
        "index_status": index_status,
        "ollama_available": ollama_available,
        "ollama_model_available": ollama_model_available,
        "ollama_status": ollama_status,
    }


def resolve_source_file(project_root: Path, relative_path: str) -> Path | None:
    """Resolve an in-project source path without permitting path traversal."""
    root = project_root.resolve()
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        logger.warning("Rejected source path outside project: %s", relative_path)
        return None
    return candidate if candidate.is_file() else None


def load_experiment_report(path: Path) -> dict[str, object] | None:
    """Read an experiment report if it contains completed annotated evaluation."""
    if not path.is_file():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        logger.warning("Could not read experiment report %s: %s", path, error)
        return None
    if (
        not isinstance(report, dict)
        or         report.get("status") not in {"complete", "provisional_ai_assisted"}
        or not isinstance(report.get("test_question_ids"), list)
        or not report["test_question_ids"]
        or not isinstance(report.get("test_metrics"), dict)
    ):
        return None
    return report
