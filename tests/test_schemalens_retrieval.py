from pathlib import Path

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

    def search(self, query_embedding, limit):
        definition = self.catalog.chunks[1]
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
