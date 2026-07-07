from __future__ import annotations

import os
import re
from glob import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

from schemalens.errors import SettingsError


PROVIDER_DEFAULT_MODELS: Dict[str, str] = {
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-sonnet-4-5",
    "openai": "gpt-5-mini",
}


def _boolean(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise SettingsError(f"{name} must be true or false")


def _integer(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise SettingsError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise SettingsError(f"{name} must be between {minimum} and {maximum}")
    return value


def _catalog_paths(project_root: Path, raw: str) -> List[Path]:
    separator = ";" if ";" in raw else ","
    values = [item.strip() for item in raw.split(separator) if item.strip()]
    if not values:
        raise SettingsError("SCHEMALENS_CATALOG_PATHS must contain at least one catalog")
    paths: List[Path] = []
    for value in values:
        has_glob = any(marker in value for marker in "*?[]")
        if has_glob:
            pattern = Path(value).expanduser()
            pattern_text = str(pattern if pattern.is_absolute() else project_root / pattern)
            matches = sorted(Path(match).resolve() for match in glob(pattern_text))
            paths.extend(match for match in matches if match.is_file())
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = project_root / path
        paths.append(path.resolve())
    paths = list(dict.fromkeys(paths))
    if not paths:
        raise SettingsError("SCHEMALENS_CATALOG_PATHS did not match any catalog files")
    return paths


def _safe_identifier(name: str, value: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise SettingsError(f"{name} must be a valid PostgreSQL identifier")
    return value


@dataclass(frozen=True)
class SchemaLensSettings:
    project_root: Path
    app_name: str
    host: str
    port: int
    use_faiss: bool
    use_postgres_vector: bool
    faiss_index_dir: Path
    postgres_vector_dsn: str
    postgres_vector_schema: str
    postgres_vector_table: str
    postgres_vector_auto_create_extension: bool
    model_provider: str
    model_name: str
    gemini_backend: str
    gemini_vertex_project: str
    gemini_vertex_location: str
    groq_api_key: str
    gemini_api_key: str
    anthropic_api_key: str
    openai_api_key: str
    huggingface_api_key: str
    huggingface_embedding_model: str
    huggingface_provider: str
    catalog_paths: List[Path]
    collection: str
    logo_video_path: Optional[Path]
    top_k: int
    max_history: int
    max_context_chars: int
    request_timeout: int
    log_level: str

    @property
    def vector_backend(self) -> str:
        return "faiss" if self.use_faiss else "postgres"

    @property
    def selected_api_key(self) -> str:
        return {
            "groq": self.groq_api_key,
            "gemini": self.gemini_api_key,
            "anthropic": self.anthropic_api_key,
            "openai": self.openai_api_key,
        }[self.model_provider]

    @property
    def provider_ready(self) -> bool:
        if self.model_provider == "gemini" and self.gemini_backend == "vertex":
            return bool(self.gemini_vertex_project and self.gemini_vertex_location)
        return bool(self.selected_api_key)

    @property
    def embeddings_ready(self) -> bool:
        return bool(self.huggingface_api_key)

    def validate_for_indexing(self) -> None:
        if not self.huggingface_api_key:
            raise SettingsError("HUGGINGFACE_API_KEY is required to build the index")
        missing = [str(path) for path in self.catalog_paths if not path.is_file()]
        if missing:
            raise SettingsError(f"Catalog files not found: {', '.join(missing)}")
        if self.use_postgres_vector and not self.postgres_vector_dsn:
            raise SettingsError(
                "POSTGRES_VECTOR_DSN is required when USE_POSTGRES_VECTOR=true"
            )

    def validate_for_chat(self) -> None:
        if self.model_provider == "gemini" and self.gemini_backend == "vertex":
            if not self.gemini_vertex_project:
                raise SettingsError(
                    "GEMINI_VERTEX_PROJECT is required when GEMINI_BACKEND=vertex"
                )
            if not self.gemini_vertex_location:
                raise SettingsError(
                    "GEMINI_VERTEX_LOCATION is required when GEMINI_BACKEND=vertex"
                )
        elif not self.selected_api_key:
            key_name = {
                "groq": "GROQ_API_KEY",
                "gemini": "GEMINI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "openai": "OPENAI_API_KEY",
            }[self.model_provider]
            raise SettingsError(
                f"{key_name} is required when MODEL_PROVIDER={self.model_provider}"
            )
        if not self.huggingface_api_key:
            raise SettingsError("HUGGINGFACE_API_KEY is required for question embeddings")
        if self.use_postgres_vector and not self.postgres_vector_dsn:
            raise SettingsError(
                "POSTGRES_VECTOR_DSN is required when USE_POSTGRES_VECTOR=true"
            )


def load_settings(
    env_file: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> SchemaLensSettings:
    root = (project_root or Path.cwd()).resolve()
    dotenv_path = env_file or (root / ".env")
    if dotenv_path.is_file():
        load_dotenv(dotenv_path=dotenv_path, override=False)

    use_faiss = _boolean("USE_FAISS", True)
    use_postgres = _boolean("USE_POSTGRES_VECTOR", False)
    if use_faiss == use_postgres:
        raise SettingsError(
            "Exactly one vector backend must be enabled: set one of USE_FAISS or "
            "USE_POSTGRES_VECTOR to true and the other to false"
        )

    provider = (
        os.getenv("PAID_LLM_PROVIDER", "").strip()
        or os.getenv("MODEL_PROVIDER", "groq").strip()
    ).lower()
    if provider not in PROVIDER_DEFAULT_MODELS:
        raise SettingsError(
            "MODEL_PROVIDER must be one of: groq, gemini, anthropic, openai"
        )
    paid_model = (
        os.getenv("PAID_GEMINI_MODEL", "").strip()
        if provider == "gemini"
        else ""
    )
    model_name = (
        paid_model
        or os.getenv("MODEL_NAME", "").strip()
        or PROVIDER_DEFAULT_MODELS[provider]
    )
    gemini_backend = os.getenv("GEMINI_BACKEND", "developer").strip().lower()
    if gemini_backend not in {"developer", "vertex"}:
        raise SettingsError("GEMINI_BACKEND must be developer or vertex")

    faiss_dir = Path(os.getenv("FAISS_INDEX_DIR", ".schemalens/faiss")).expanduser()
    if not faiss_dir.is_absolute():
        faiss_dir = root / faiss_dir
    logo_value = os.getenv("SCHEMALENS_LOGO_VIDEO_PATH", "").strip()
    logo_path: Optional[Path] = None
    if logo_value:
        logo_path = Path(logo_value).expanduser()
        if not logo_path.is_absolute():
            logo_path = root / logo_path
        logo_path = logo_path.resolve()

    collection = os.getenv("SCHEMALENS_COLLECTION", "schema_catalog").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", collection):
        raise SettingsError(
            "SCHEMALENS_COLLECTION may contain letters, numbers, dot, dash, or underscore"
        )

    return SchemaLensSettings(
        project_root=root,
        app_name=os.getenv("SCHEMALENS_APP_NAME", "SchemaLens").strip() or "SchemaLens",
        host=os.getenv("SCHEMALENS_HOST", "127.0.0.1").strip(),
        port=_integer("SCHEMALENS_PORT", 8000, 1, 65535),
        use_faiss=use_faiss,
        use_postgres_vector=use_postgres,
        faiss_index_dir=faiss_dir.resolve(),
        postgres_vector_dsn=os.getenv("POSTGRES_VECTOR_DSN", "").strip(),
        postgres_vector_schema=_safe_identifier(
            "POSTGRES_VECTOR_SCHEMA",
            os.getenv("POSTGRES_VECTOR_SCHEMA", "schemalens").strip(),
        ),
        postgres_vector_table=_safe_identifier(
            "POSTGRES_VECTOR_TABLE",
            os.getenv("POSTGRES_VECTOR_TABLE", "knowledge_chunks").strip(),
        ),
        postgres_vector_auto_create_extension=_boolean(
            "POSTGRES_VECTOR_AUTO_CREATE_EXTENSION", False
        ),
        model_provider=provider,
        model_name=model_name,
        gemini_backend=gemini_backend,
        gemini_vertex_project=os.getenv("GEMINI_VERTEX_PROJECT", "").strip(),
        gemini_vertex_location=os.getenv(
            "GEMINI_VERTEX_LOCATION", "us-central1"
        ).strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        huggingface_api_key=os.getenv("HUGGINGFACE_API_KEY", "").strip(),
        huggingface_embedding_model=os.getenv(
            "HUGGINGFACE_EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        ).strip(),
        huggingface_provider=os.getenv(
            "HUGGINGFACE_PROVIDER", "hf-inference"
        ).strip(),
        catalog_paths=_catalog_paths(
            root,
            os.getenv(
                "SCHEMALENS_CATALOG_PATHS", "output/manifests/catalog.json"
            ),
        ),
        collection=collection,
        logo_video_path=logo_path,
        top_k=_integer("SCHEMALENS_TOP_K", 8, 1, 30),
        max_history=_integer("SCHEMALENS_MAX_HISTORY", 10, 0, 30),
        max_context_chars=_integer(
            "SCHEMALENS_MAX_CONTEXT_CHARS", 30000, 4000, 120000
        ),
        request_timeout=_integer("SCHEMALENS_REQUEST_TIMEOUT", 90, 10, 300),
        log_level=os.getenv("SCHEMALENS_LOG_LEVEL", "INFO").strip().upper(),
    )
