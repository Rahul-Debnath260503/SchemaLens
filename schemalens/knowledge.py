from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from schemalens.errors import KnowledgeBaseError
from schemalens.models import KnowledgeChunk


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise KnowledgeBaseError(f"Knowledge artifact not found: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise KnowledgeBaseError(f"Cannot read knowledge artifact {path}: {exc}") from exc


def _split_text(text: str, max_chars: int = 5500, overlap: int = 500) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            newline = text.rfind("\n", start + max_chars // 2, end)
            whitespace = text.rfind(" ", start + max_chars // 2, end)
            split_at = max(newline, whitespace)
            if split_at > start:
                end = split_at
        part = text[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _chunk_id(object_id: str, section: str, index: int, text: str) -> str:
    digest = hashlib.sha256(
        f"{object_id}\0{section}\0{index}\0{text}".encode("utf-8")
    ).hexdigest()[:20]
    return f"{object_id}:{section}:{digest}"


class KnowledgeCatalog:
    def __init__(self, catalog_paths: Sequence[Path]) -> None:
        self.catalog_paths = list(catalog_paths)
        self.chunks: List[KnowledgeChunk] = []
        self.objects: Dict[str, Dict[str, Any]] = {}
        self.overview_chunks: Dict[str, KnowledgeChunk] = {}
        self.neighbors: Dict[str, Set[str]] = defaultdict(set)
        self.sources: Set[str] = set()
        self.source_labels: Dict[str, str] = {}
        self.source_object_counts: Counter[str] = Counter()
        self.schemas: Counter[str] = Counter()
        self.object_types: Counter[str] = Counter()
        self.fingerprint = ""

    def load(self) -> "KnowledgeCatalog":
        self.chunks = []
        self.objects = {}
        self.overview_chunks = {}
        self.neighbors = defaultdict(set)
        self.sources = set()
        self.source_labels = {}
        self.source_object_counts = Counter()
        self.schemas = Counter()
        self.object_types = Counter()
        fingerprint_parts: List[str] = []

        for catalog_path in self.catalog_paths:
            catalog = _read_json(catalog_path)
            source_database = str(catalog.get("source_database") or "unknown")
            self.sources.add(source_database)
            self.source_labels[source_database] = self._source_label(source_database)
            output_root = catalog_path.parent.parent
            fingerprint_parts.append(str(catalog.get("generated_at") or ""))
            for entry in catalog.get("objects", []):
                object_id = str(entry["object_id"])
                if object_id in self.objects:
                    raise KnowledgeBaseError(
                        f"Duplicate object_id across catalogs: {object_id}"
                    )
                enriched_entry = dict(entry)
                enriched_entry["source_database"] = source_database
                enriched_entry["catalog_path"] = str(catalog_path)
                self.objects[object_id] = enriched_entry
                self.source_object_counts[source_database] += 1
                self.schemas[str(entry.get("schema_name") or "unknown")] += 1
                self.object_types[str(entry.get("object_type") or "unknown")] += 1
                fingerprint_parts.append(str(entry.get("content_hash") or object_id))

                object_document: Dict[str, Any] = {}
                json_artifact = entry.get("artifacts", {}).get("json")
                if json_artifact:
                    artifact_path = output_root / Path(json_artifact)
                    if artifact_path.is_file():
                        object_document = _read_json(artifact_path)
                object_chunks = self._chunks_for_object(
                    source_database,
                    enriched_entry,
                    object_document,
                )
                self.chunks.extend(object_chunks)
                if object_chunks:
                    self.overview_chunks[object_id] = object_chunks[0]

            graph_path = output_root / "manifests" / "dependency-graph.json"
            if graph_path.is_file():
                graph = _read_json(graph_path)
                for edge in graph.get("edges", []):
                    source_id = str(edge.get("source_id") or "")
                    target_id = str(edge.get("target_id") or "")
                    if source_id and target_id:
                        self.neighbors[source_id].add(target_id)
                        self.neighbors[target_id].add(source_id)

        fingerprint_parts.extend(
            [str(path.resolve()) for path in sorted(self.catalog_paths)]
        )
        self.fingerprint = hashlib.sha256(
            "\n".join(fingerprint_parts).encode("utf-8")
        ).hexdigest()
        if not self.chunks:
            raise KnowledgeBaseError("No searchable chunks were produced from the catalogs")
        return self

    @staticmethod
    def _source_label(source_database: str) -> str:
        parts = [part for part in source_database.split(":") if part]
        if len(parts) >= 3:
            return parts[-1]
        return source_database

    def resolve_source(self, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if value in self.sources:
            return value
        lowered = value.lower()
        matches = [
            source
            for source, label in self.source_labels.items()
            if label.lower() == lowered or source.lower() == lowered
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise KnowledgeBaseError(
                f"Database name {value!r} is ambiguous. Use the full source_database value."
            )
        raise KnowledgeBaseError(
            f"Database {value!r} is not indexed. Re-run extraction and schemalens index."
        )

    def available_databases(self) -> List[Dict[str, Any]]:
        return [
            {
                "label": self.source_labels.get(source, source),
                "source_database": source,
                "object_count": self.source_object_counts.get(source, 0),
            }
            for source in sorted(
                self.sources,
                key=lambda item: (self.source_labels.get(item, item).lower(), item),
            )
        ]

    def _chunks_for_object(
        self,
        source_database: str,
        entry: Dict[str, Any],
        document: Dict[str, Any],
    ) -> List[KnowledgeChunk]:
        object_id = str(entry["object_id"])
        object_type = str(entry.get("object_type") or "object")
        schema_name = str(entry.get("schema_name") or "unknown")
        object_name = str(entry.get("object_name") or "unknown")
        identity = str(entry.get("identity") or object_name)
        fully_qualified_name = str(
            entry.get("fully_qualified_name") or f"{schema_name}.{object_name}"
        )
        summary = str(entry.get("summary") or "No database comment is available.")
        tags = ", ".join(str(tag) for tag in entry.get("business_tags", []))
        dependencies = ", ".join(
            str(value) for value in entry.get("dependencies", [])
        )
        columns = entry.get("columns", [])
        column_lines = [
            f"- {column.get('name')}: {column.get('type')}"
            + (
                f" - {column.get('description')}"
                if column.get("description")
                else ""
            )
            for column in columns
        ]
        overview = "\n".join(
            part
            for part in [
                f"Database source: {source_database}",
                f"Object type: {object_type}",
                f"Object: {fully_qualified_name}",
                f"Identity: {identity}",
                f"Purpose: {summary}",
                f"Business tags: {tags}" if tags else "",
                "Columns:\n" + "\n".join(column_lines) if column_lines else "",
                f"Dependency object IDs: {dependencies}" if dependencies else "",
            ]
            if part
        )
        raw = document.get("raw", {}) if document else {}
        metadata = {
            "fully_qualified_name": fully_qualified_name,
            "section": "overview",
            "summary": summary,
            "column_names": [column.get("name") for column in columns],
            "dependencies": entry.get("dependencies", []),
            "artifacts": entry.get("artifacts", {}),
            "description": document.get("description") if document else None,
            "inference": document.get("enrichment", {}).get("inference", {})
            if document
            else {},
        }
        chunks = [
            KnowledgeChunk(
                chunk_id=_chunk_id(object_id, "overview", 0, overview),
                object_id=object_id,
                source_database=source_database,
                object_type=object_type,
                schema_name=schema_name,
                object_name=object_name,
                identity=identity,
                title=f"{object_type.title()} {fully_qualified_name}",
                text=overview,
                content_hash=str(entry.get("content_hash") or ""),
                metadata=metadata,
            )
        ]

        ddl = str(document.get("ddl") or "").strip()
        if ddl:
            for index, text in enumerate(_split_text(ddl)):
                chunks.append(
                    KnowledgeChunk(
                        chunk_id=_chunk_id(object_id, "definition", index, text),
                        object_id=object_id,
                        source_database=source_database,
                        object_type=object_type,
                        schema_name=schema_name,
                        object_name=object_name,
                        identity=identity,
                        title=f"Definition {index + 1}: {fully_qualified_name}",
                        text=(
                            f"Database definition for {fully_qualified_name} "
                            f"({object_type}):\n{text}"
                        ),
                        content_hash=str(entry.get("content_hash") or ""),
                        metadata={
                            "fully_qualified_name": fully_qualified_name,
                            "section": "definition",
                            "part": index + 1,
                            "artifacts": entry.get("artifacts", {}),
                        },
                    )
                )
        return chunks

    def overview_for(self, object_id: str) -> Optional[KnowledgeChunk]:
        return self.overview_chunks.get(object_id)

    def stats(self) -> Dict[str, Any]:
        return {
            "catalog_count": len(self.catalog_paths),
            "source_count": len(self.sources),
            "sources": sorted(self.sources),
            "available_databases": self.available_databases(),
            "object_count": len(self.objects),
            "chunk_count": len(self.chunks),
            "schema_count": len(self.schemas),
            "schemas": dict(self.schemas.most_common()),
            "object_types": dict(self.object_types),
            "fingerprint": self.fingerprint,
        }
