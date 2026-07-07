from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from schemalens.config import SchemaLensSettings
from schemalens.embeddings import HuggingFaceEmbedder
from schemalens.knowledge import KnowledgeCatalog
from schemalens.models import IndexResponse
from schemalens.vectorstores import VectorStore, create_vector_store


LOGGER = logging.getLogger(__name__)


class IndexingService:
    def __init__(
        self,
        settings: SchemaLensSettings,
        embedder: Optional[HuggingFaceEmbedder] = None,
        vector_store: Optional[VectorStore] = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder or HuggingFaceEmbedder(settings)
        self.vector_store = vector_store or create_vector_store(settings)

    def build(self) -> IndexResponse:
        self.settings.validate_for_indexing()
        catalog = KnowledgeCatalog(self.settings.catalog_paths).load()
        LOGGER.info(
            "Building %s index for %s objects and %s chunks",
            self.settings.vector_backend,
            len(catalog.objects),
            len(catalog.chunks),
        )
        embeddings = self.embedder.embed([chunk.text for chunk in catalog.chunks])
        dimension = int(embeddings.shape[1])
        manifest: Dict[str, Any] = {
            "schema_version": "1.0",
            "application": self.settings.app_name,
            "backend": self.settings.vector_backend,
            "collection": self.settings.collection,
            "embedding_model": self.settings.huggingface_embedding_model,
            "embedding_dimension": dimension,
            "catalog_fingerprint": catalog.fingerprint,
            "catalog_paths": [str(path) for path in self.settings.catalog_paths],
            "catalog_count": len(self.settings.catalog_paths),
            "object_count": len(catalog.objects),
            "chunk_count": len(catalog.chunks),
            "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        }
        self.vector_store.build(catalog.chunks, embeddings, manifest)
        LOGGER.info("SchemaLens index built successfully")
        return IndexResponse(
            status="success",
            backend=self.settings.vector_backend,
            collection=self.settings.collection,
            catalog_count=len(self.settings.catalog_paths),
            object_count=len(catalog.objects),
            chunk_count=len(catalog.chunks),
            embedding_dimension=dimension,
            fingerprint=catalog.fingerprint,
        )
