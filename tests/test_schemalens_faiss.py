from pathlib import Path

import numpy as np

from schemalens.models import KnowledgeChunk
from schemalens.vectorstores.faiss_store import FaissVectorStore
from tests.schemalens_helpers import build_catalog, settings_for


def chunk(name: str) -> KnowledgeChunk:
    return KnowledgeChunk(
        chunk_id=f"chunk-{name}",
        object_id=f"object-{name}",
        source_database="test-db",
        object_type="table",
        schema_name="public",
        object_name=name,
        identity=name,
        title=name,
        text=f"Information about {name}",
        content_hash=name,
        metadata={"fully_qualified_name": f"public.{name}"},
    )


def test_faiss_round_trip_uses_cosine_similarity(monkeypatch, tmp_path: Path) -> None:
    settings = settings_for(monkeypatch, tmp_path, build_catalog(tmp_path))
    store = FaissVectorStore(settings)
    chunks = [chunk("rainfall"), chunk("groundwater")]
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    manifest = {"chunk_count": 2, "embedding_dimension": 2}

    store.build(chunks, vectors, manifest)
    reloaded = FaissVectorStore(settings)
    hits = reloaded.search(np.asarray([0.9, 0.1], dtype="float32"), 2)

    assert hits[0].chunk.object_name == "rainfall"
    assert hits[0].score > hits[1].score
    assert reloaded.manifest()["chunk_count"] == 2

