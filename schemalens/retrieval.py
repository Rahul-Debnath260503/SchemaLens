from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from schemalens.config import SchemaLensSettings
from schemalens.errors import KnowledgeBaseError
from schemalens.knowledge import KnowledgeCatalog
from schemalens.models import KnowledgeChunk, SearchHit
from schemalens.vectorstores import VectorStore


def _tokens(value: str) -> Set[str]:
    return {
        token.lower()
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}", value)
    }


def _requested_object_types(question: str) -> Set[str]:
    lowered = question.lower()
    requested: Set[str] = set()
    mappings = {
        "table": (r"\btables?\b",),
        "view": (r"\bviews?\b",),
        "function": (r"\bfunctions?\b",),
        "procedure": (r"\bprocedures?\b", r"\bstored\s+procedures?\b"),
        "index": (r"\bindexes?\b", r"\bindices\b"),
        "sequence": (r"\bsequences?\b",),
    }
    for object_type, patterns in mappings.items():
        if any(re.search(pattern, lowered) for pattern in patterns):
            requested.add(object_type)
    return requested


class HybridRetriever:
    def __init__(
        self,
        settings: SchemaLensSettings,
        catalog: KnowledgeCatalog,
        vector_store: VectorStore,
    ) -> None:
        self.settings = settings
        self.catalog = catalog
        self.vector_store = vector_store

    def validate_index(self) -> Dict[str, object]:
        manifest = self.vector_store.manifest()
        if not manifest:
            raise KnowledgeBaseError(
                f"{self.settings.vector_backend} index is not built. "
                "Run: python -m schemalens index"
            )
        if manifest.get("catalog_fingerprint") != self.catalog.fingerprint:
            raise KnowledgeBaseError(
                "The extracted database catalog changed after indexing. "
                "Run: python -m schemalens index"
            )
        if (
            manifest.get("embedding_model")
            != self.settings.huggingface_embedding_model
        ):
            raise KnowledgeBaseError(
                "The configured embedding model differs from the built index. Rebuild it."
            )
        return manifest

    def _lexical(
        self,
        question: str,
        limit: int,
        source_databases: Optional[Set[str]] = None,
    ) -> List[SearchHit]:
        query_tokens = _tokens(question)
        lowered = question.lower()
        scored: List[SearchHit] = []
        for chunk in self.catalog.chunks:
            if source_databases and chunk.source_database not in source_databases:
                continue
            chunk_tokens = _tokens(chunk.text)
            overlap = len(query_tokens & chunk_tokens)
            if overlap == 0:
                continue
            score = overlap / max(len(query_tokens), 1)
            object_name = chunk.object_name.lower()
            qualified = f"{chunk.schema_name}.{chunk.object_name}".lower()
            if qualified in lowered:
                score += 1.0
            elif re.search(
                r"(?<![A-Za-z0-9_])"
                + re.escape(object_name)
                + r"(?![A-Za-z0-9_])",
                lowered,
            ):
                score += 0.6
            if chunk.metadata.get("section") == "overview":
                score += 0.08
            scored.append(
                SearchHit(
                    chunk=chunk,
                    score=score,
                    lexical_score=score,
                    retrieval_reason="keyword",
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:limit]

    def search(
        self,
        question: str,
        query_embedding: np.ndarray,
        limit: int,
        source_databases: Optional[Set[str]] = None,
    ) -> List[SearchHit]:
        self.validate_index()
        semantic = self.vector_store.search(
            query_embedding,
            limit * 4,
            source_databases=source_databases,
        )
        lexical = self._lexical(question, limit * 4, source_databases)

        merged: Dict[str, SearchHit] = {}
        for rank, hit in enumerate(semantic):
            normalized = max(0.0, min(1.0, (hit.vector_score + 1.0) / 2.0))
            hit.score = 0.72 * normalized + 0.28 * (1.0 / (rank + 1))
            merged[hit.chunk.chunk_id] = hit
        max_lexical = max((hit.lexical_score for hit in lexical), default=1.0)
        for rank, hit in enumerate(lexical):
            lexical_score = hit.lexical_score / max(max_lexical, 1.0)
            if hit.chunk.chunk_id in merged:
                current = merged[hit.chunk.chunk_id]
                current.lexical_score = hit.lexical_score
                current.score += 0.35 * lexical_score
                current.retrieval_reason = "semantic + keyword"
            else:
                hit.score = 0.45 * lexical_score + 0.1 * (1.0 / (rank + 1))
                merged[hit.chunk.chunk_id] = hit

        requested_types = _requested_object_types(question)
        if requested_types:
            for hit in merged.values():
                if hit.chunk.object_type in requested_types:
                    hit.score += 0.24
                elif hit.chunk.object_type in {"index", "sequence"}:
                    hit.score -= 0.12

        ranked = sorted(merged.values(), key=lambda item: item.score, reverse=True)
        selected: List[SearchHit] = []
        per_object: Dict[str, int] = defaultdict(int)
        selected_chunks: Set[str] = set()
        for hit in ranked:
            if per_object[hit.chunk.object_id] >= 2:
                continue
            selected.append(hit)
            selected_chunks.add(hit.chunk.chunk_id)
            per_object[hit.chunk.object_id] += 1
            overview = self.catalog.overview_for(hit.chunk.object_id)
            if (
                overview
                and overview.chunk_id not in selected_chunks
                and per_object[hit.chunk.object_id] < 2
                and hit.chunk.metadata.get("section") != "overview"
            ):
                selected.append(
                    SearchHit(
                        chunk=overview,
                        score=hit.score * 0.96,
                        retrieval_reason="object overview",
                    )
                )
                selected_chunks.add(overview.chunk_id)
                per_object[hit.chunk.object_id] += 1
            if len(selected) >= limit:
                break

        top_objects = [hit.chunk.object_id for hit in selected[:3]]
        for object_id in top_objects:
            for neighbor_id in sorted(self.catalog.neighbors.get(object_id, set())):
                overview = self.catalog.overview_for(neighbor_id)
                if not overview or overview.chunk_id in selected_chunks:
                    continue
                if source_databases and overview.source_database not in source_databases:
                    continue
                selected.append(
                    SearchHit(
                        chunk=overview,
                        score=0.35,
                        retrieval_reason="dependency graph",
                    )
                )
                selected_chunks.add(overview.chunk_id)
                if len(selected) >= limit + 3:
                    break
            if len(selected) >= limit + 3:
                break
        return selected[: limit + 3]
