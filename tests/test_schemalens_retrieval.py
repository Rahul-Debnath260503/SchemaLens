from pathlib import Path
import json

import numpy as np

from schemalens.knowledge import KnowledgeCatalog
from schemalens.models import SearchHit
from schemalens.retrieval import HybridRetriever
from schemalens.retrieval import _requested_object_types
from schemalens.vectorstores.base import VectorStore
from tests.schemalens_helpers import build_catalog, settings_for


class FakeStore(VectorStore):
    def __init__(self, catalog: KnowledgeCatalog) -> None:
        self.catalog = catalog

    def build(self, chunks, embeddings, manifest):
        return None

    def search(self, query_embedding, limit, source_databases=None):
        definition = self.catalog.chunks[1]
        if source_databases and definition.source_database not in source_databases:
            return []
        return [
            SearchHit(
                chunk=definition,
                score=0.8,
                vector_score=0.8,
            )
        ]

    def manifest(self):
        return {
            "chunk_count": len(self.catalog.chunks),
            "catalog_fingerprint": self.catalog.fingerprint,
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        }


def test_hybrid_retrieval_combines_definition_and_overview(
    monkeypatch, tmp_path: Path
) -> None:
    catalog_path = build_catalog(tmp_path)
    settings = settings_for(monkeypatch, tmp_path, catalog_path)
    catalog = KnowledgeCatalog([catalog_path]).load()
    retriever = HybridRetriever(settings, catalog, FakeStore(catalog))

    hits = retriever.search(
        "Which table stores rainfall amount_mm?",
        np.asarray([1.0, 0.0], dtype="float32"),
        4,
    )

    assert hits[0].chunk.object_name == "rainfall"
    assert {hit.chunk.metadata["section"] for hit in hits} == {
        "overview",
        "definition",
    }
    assert any("keyword" in hit.retrieval_reason for hit in hits)


def test_question_object_type_intent_is_detected() -> None:
    assert _requested_object_types("Which table stores rainfall?") == {"table"}
    assert _requested_object_types("Which functions call a stored procedure?") == {
        "function",
        "procedure",
    }


def test_database_scope_filters_lexical_and_dependency_hits(
    monkeypatch, tmp_path: Path
) -> None:
    odisha_catalog = build_catalog(tmp_path / "odisha")
    analytics_catalog = build_catalog(tmp_path / "analytics")
    analytics_output = analytics_catalog.parent.parent
    analytics_table = analytics_output / "tables" / "dss.rainfall.json"
    analytics_document = json.loads(analytics_table.read_text(encoding="utf-8"))
    analytics_document["source_database"] = "postgresql:analytics:analytics_db"
    analytics_document["object_id"] = "table:analytics.rainfall:def456"
    analytics_document["fully_qualified_name"] = "analytics.rainfall"
    analytics_document["schema_name"] = "analytics"
    analytics_document["description"] = "Analytics rainfall archive"
    analytics_table.write_text(json.dumps(analytics_document), encoding="utf-8")

    analytics_payload = json.loads(analytics_catalog.read_text(encoding="utf-8"))
    analytics_payload["source_database"] = "postgresql:analytics:analytics_db"
    analytics_payload["objects"][0]["object_id"] = "table:analytics.rainfall:def456"
    analytics_payload["objects"][0]["schema_name"] = "analytics"
    analytics_payload["objects"][0]["fully_qualified_name"] = "analytics.rainfall"
    analytics_payload["objects"][0]["summary"] = "Analytics rainfall archive"
    analytics_catalog.write_text(json.dumps(analytics_payload), encoding="utf-8")

    settings = settings_for(monkeypatch, tmp_path, odisha_catalog)
    catalog = KnowledgeCatalog([odisha_catalog, analytics_catalog]).load()
    retriever = HybridRetriever(settings, catalog, FakeStore(catalog))

    hits = retriever.search(
        "Which table stores rainfall?",
        np.asarray([1.0, 0.0], dtype="float32"),
        6,
        source_databases={"postgresql:analytics:analytics_db"},
    )

    assert hits
    assert {hit.chunk.source_database for hit in hits} == {
        "postgresql:analytics:analytics_db"
    }
