from pathlib import Path

import pytest

from schemalens.config import load_settings
from schemalens.errors import SettingsError


ENV_KEYS = [
    "USE_FAISS",
    "USE_POSTGRES_VECTOR",
    "MODEL_PROVIDER",
    "MODEL_NAME",
    "PAID_LLM_PROVIDER",
    "PAID_GEMINI_MODEL",
    "GEMINI_BACKEND",
    "GEMINI_VERTEX_PROJECT",
    "GEMINI_VERTEX_LOCATION",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "HUGGINGFACE_API_KEY",
    "SCHEMALENS_CATALOG_PATHS",
    "FAISS_INDEX_DIR",
]


def prepare_environment(monkeypatch, tmp_path: Path) -> None:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("USE_FAISS", "true")
    monkeypatch.setenv("USE_POSTGRES_VECTOR", "false")
    monkeypatch.setenv("MODEL_PROVIDER", "groq")
    monkeypatch.setenv("SCHEMALENS_CATALOG_PATHS", "catalog.json")


def test_exactly_one_vector_backend_is_required(monkeypatch, tmp_path: Path) -> None:
    prepare_environment(monkeypatch, tmp_path)
    monkeypatch.setenv("USE_POSTGRES_VECTOR", "true")

    with pytest.raises(SettingsError, match="Exactly one vector backend"):
        load_settings(tmp_path / "missing.env", tmp_path)


def test_provider_key_selection_and_relative_paths(monkeypatch, tmp_path: Path) -> None:
    prepare_environment(monkeypatch, tmp_path)
    monkeypatch.setenv("MODEL_PROVIDER", "gemini")
    monkeypatch.setenv("MODEL_NAME", "gemini-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    monkeypatch.setenv("GROQ_API_KEY", "unused-secret")

    settings = load_settings(tmp_path / "missing.env", tmp_path)

    assert settings.model_provider == "gemini"
    assert settings.model_name == "gemini-test"
    assert settings.selected_api_key == "gemini-secret"
    assert settings.vector_backend == "faiss"
    assert settings.catalog_paths == [(tmp_path / "catalog.json").resolve()]


def test_catalog_paths_support_profile_globs(monkeypatch, tmp_path: Path) -> None:
    prepare_environment(monkeypatch, tmp_path)
    first = tmp_path / "output" / "default" / "manifests" / "catalog.json"
    second = tmp_path / "output" / "analytics" / "manifests" / "catalog.json"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_text("{}", encoding="utf-8")
    second.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("SCHEMALENS_CATALOG_PATHS", "output/*/manifests/catalog.json")

    settings = load_settings(tmp_path / "missing.env", tmp_path)

    assert settings.catalog_paths == sorted([first.resolve(), second.resolve()])


def test_postgres_backend_requires_dsn_for_indexing(monkeypatch, tmp_path: Path) -> None:
    prepare_environment(monkeypatch, tmp_path)
    monkeypatch.setenv("USE_FAISS", "false")
    monkeypatch.setenv("USE_POSTGRES_VECTOR", "true")
    monkeypatch.setenv("HUGGINGFACE_API_KEY", "hf-test")
    catalog = tmp_path / "catalog.json"
    catalog.write_text("{}", encoding="utf-8")

    settings = load_settings(tmp_path / "missing.env", tmp_path)

    with pytest.raises(SettingsError, match="POSTGRES_VECTOR_DSN"):
        settings.validate_for_indexing()


def test_paid_gemini_vertex_aliases_take_precedence(monkeypatch, tmp_path: Path) -> None:
    prepare_environment(monkeypatch, tmp_path)
    monkeypatch.setenv("MODEL_PROVIDER", "groq")
    monkeypatch.setenv("MODEL_NAME", "unused-groq-model")
    monkeypatch.setenv("PAID_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("PAID_GEMINI_MODEL", "gemini-2.5-pro")
    monkeypatch.setenv("GEMINI_BACKEND", "vertex")
    monkeypatch.setenv("GEMINI_VERTEX_PROJECT", "test-project")
    monkeypatch.setenv("GEMINI_VERTEX_LOCATION", "us-central1")
    monkeypatch.setenv("HUGGINGFACE_API_KEY", "hf-test")

    settings = load_settings(tmp_path / "missing.env", tmp_path)

    assert settings.model_provider == "gemini"
    assert settings.model_name == "gemini-2.5-pro"
    assert settings.gemini_backend == "vertex"
    assert settings.gemini_vertex_project == "test-project"
    assert settings.gemini_vertex_location == "us-central1"
    assert settings.provider_ready is True
    settings.validate_for_chat()


def test_vertex_backend_requires_project(monkeypatch, tmp_path: Path) -> None:
    prepare_environment(monkeypatch, tmp_path)
    monkeypatch.setenv("PAID_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_BACKEND", "vertex")
    monkeypatch.setenv("HUGGINGFACE_API_KEY", "hf-test")

    settings = load_settings(tmp_path / "missing.env", tmp_path)

    with pytest.raises(SettingsError, match="GEMINI_VERTEX_PROJECT"):
        settings.validate_for_chat()
