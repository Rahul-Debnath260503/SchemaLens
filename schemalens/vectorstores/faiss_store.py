from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

from schemalens.config import SchemaLensSettings
from schemalens.embeddings import normalize_vectors
from schemalens.errors import KnowledgeBaseError
from schemalens.models import KnowledgeChunk, SearchHit
from schemalens.vectorstores.base import VectorStore


class FaissVectorStore(VectorStore):
    def __init__(self, settings: SchemaLensSettings) -> None:
        self.index_dir = settings.faiss_index_dir
        self.index_path = self.index_dir / "index.faiss"
        self.metadata_path = self.index_dir / "chunks.json"
        self.manifest_path = self.index_dir / "manifest.json"
        self._index: Any = None
        self._chunks: List[KnowledgeChunk] = []

    @staticmethod
    def _faiss() -> Any:
        try:
            import faiss
        except ImportError as exc:
            raise KnowledgeBaseError(
                "FAISS is selected but faiss-cpu is not installed; "
                "run pip install -r requirements.txt"
            ) from exc
        return faiss

    def build(
        self,
        chunks: Sequence[KnowledgeChunk],
        embeddings: np.ndarray,
        manifest: Dict[str, Any],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise KnowledgeBaseError("Chunk and embedding counts do not match")
        if len(chunks) == 0:
            raise KnowledgeBaseError("Cannot build an empty FAISS index")
        faiss = self._faiss()
        vectors = normalize_vectors(embeddings)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        self.metadata_path.write_text(
            json.dumps(
                [chunk.to_dict() for chunk in chunks],
                ensure_ascii=True,
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        self._index = index
        self._chunks = list(chunks)

    def _load(self) -> None:
        if self._index is not None and self._chunks:
            return
        if not self.index_path.is_file() or not self.metadata_path.is_file():
            raise KnowledgeBaseError(
                "FAISS index is not built. Run: python -m schemalens index"
            )
        faiss = self._faiss()
        try:
            self._index = faiss.read_index(str(self.index_path))
            values = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self._chunks = [KnowledgeChunk.from_dict(value) for value in values]
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            raise KnowledgeBaseError(f"Cannot load FAISS index: {exc}") from exc
        if self._index.ntotal != len(self._chunks):
            raise KnowledgeBaseError("FAISS index and chunk metadata are inconsistent")

    def search(
        self,
        query_embedding: np.ndarray,
        limit: int,
        source_databases: Optional[Set[str]] = None,
    ) -> List[SearchHit]:
        self._load()
        vector = normalize_vectors(np.asarray(query_embedding, dtype="float32"))
        if vector.shape[1] != self._index.d:
            raise KnowledgeBaseError(
                "Query embedding dimension does not match the FAISS index. Rebuild the index."
            )
        count = len(self._chunks) if source_databases else min(limit, len(self._chunks))
        scores, positions = self._index.search(vector, count)
        hits: List[SearchHit] = []
        for score, position in zip(scores[0], positions[0]):
            if position < 0:
                continue
            chunk = self._chunks[int(position)]
            if source_databases and chunk.source_database not in source_databases:
                continue
            hits.append(
                SearchHit(
                    chunk=chunk,
                    score=float(score),
                    vector_score=float(score),
                    retrieval_reason="semantic",
                )
            )
            if len(hits) >= limit:
                break
        return hits

    def manifest(self) -> Dict[str, Any]:
        if not self.manifest_path.is_file():
            return {}
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
