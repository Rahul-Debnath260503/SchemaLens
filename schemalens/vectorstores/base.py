from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

from schemalens.models import KnowledgeChunk, SearchHit


class VectorStore(ABC):
    @abstractmethod
    def build(
        self,
        chunks: Sequence[KnowledgeChunk],
        embeddings: np.ndarray,
        manifest: Dict[str, Any],
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        limit: int,
        source_databases: Optional[Set[str]] = None,
    ) -> List[SearchHit]:
        raise NotImplementedError

    @abstractmethod
    def manifest(self) -> Dict[str, Any]:
        raise NotImplementedError

    def is_ready(self) -> bool:
        manifest = self.manifest()
        return bool(manifest.get("chunk_count"))

    def close(self) -> None:
        return None
