import json
from pathlib import Path

from schemalens.config import load_settings


def build_catalog(tmp_path: Path) -> Path:
    output = tmp_path / "output"
    manifests = output / "manifests"
    tables = output / "tables"
    manifests.mkdir(parents=True)
    tables.mkdir(parents=True)
    object_id = "table:dss.rainfall:abc123"
    document = {
        "object_id": object_id,
        "object_type": "table",
        "schema_name": "dss",
        "object_name": "rainfall",
        "identity": "rainfall",
        "fully_qualified_name": "dss.rainfall",
        "source_database": "postgresql:test:odisha",
        "ddl": 'CREATE TABLE "dss"."rainfall" ("amount_mm" numeric);',
        "description": "Daily rainfall observations",
        "dependencies": [],
        "raw": {
            "sample_row": {"amount_mm": "secret-sample-value"},
            "columns": [{"column_name": "amount_mm"}],
        },
        "enrichment": {"inference": {"is_inferred": False}},
    }
    (tables / "dss.rainfall.json").write_text(
        json.dumps(document), encoding="utf-8"
    )
    catalog = {
        "schema_version": "1.0",
        "source_database": "postgresql:test:odisha",
        "generated_at": "2026-01-01T00:00:00Z",
        "object_count": 1,
        "objects": [
            {
                "object_id": object_id,
                "object_type": "table",
                "schema_name": "dss",
                "object_name": "rainfall",
                "identity": "rainfall",
                "fully_qualified_name": "dss.rainfall",
                "summary": "Daily rainfall observations",
                "business_tags": ["rainfall", "weather"],
                "dependencies": [],
                "columns": [
                    {
                        "name": "amount_mm",
                        "type": "numeric",
                        "description": "Rainfall in millimetres",
                    }
                ],
                "content_hash": "hash-rainfall",
                "artifacts": {"json": "tables/dss.rainfall.json"},
            }
        ],
    }
    catalog_path = manifests / "catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    graph = {
        "nodes": [{"object_id": object_id}],
        "edges": [],
    }
    (manifests / "dependency-graph.json").write_text(
        json.dumps(graph), encoding="utf-8"
    )
    return catalog_path


def settings_for(monkeypatch, tmp_path: Path, catalog_path: Path):
    values = {
        "USE_FAISS": "true",
        "USE_POSTGRES_VECTOR": "false",
        "MODEL_PROVIDER": "groq",
        "MODEL_NAME": "test-model",
        "PAID_LLM_PROVIDER": "",
        "PAID_GEMINI_MODEL": "",
        "GEMINI_BACKEND": "developer",
        "GEMINI_VERTEX_PROJECT": "",
        "GEMINI_VERTEX_LOCATION": "us-central1",
        "GROQ_API_KEY": "",
        "GEMINI_API_KEY": "",
        "ANTHROPIC_API_KEY": "",
        "OPENAI_API_KEY": "",
        "HUGGINGFACE_API_KEY": "",
        "SCHEMALENS_CATALOG_PATHS": str(catalog_path),
        "FAISS_INDEX_DIR": str(tmp_path / "faiss"),
        "SCHEMALENS_LOGO_VIDEO_PATH": "",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    return load_settings(tmp_path / "missing.env", tmp_path)
