from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from db_introspection.config import AppConfig
from db_introspection.models import (
    DatabaseObject,
    DependencyEdge,
    ExtractionBundle,
    json_safe,
    utc_timestamp,
)


OBJECT_DIRECTORIES = {
    "table": "tables",
    "view": "views",
    "function": "functions",
    "procedure": "procedures",
    "index": "indexes",
    "sequence": "sequences",
}

LOGGER = logging.getLogger(__name__)
# Managed Windows workspaces can permit file writes while denying rename/delete.
_ATOMIC_REPLACE_SUPPORTED = os.name != "nt"


def _direct_write(path: Path, content: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
        handle.flush()


def _atomic_write(path: Path, content: str, overwrite: bool) -> None:
    global _ATOMIC_REPLACE_SUPPORTED
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists and overwrite is disabled: {path}")
    if not _ATOMIC_REPLACE_SUPPORTED:
        _direct_write(path, content)
        return
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.replace(temporary_name, path)
        except PermissionError:
            # Some managed Windows workspaces permit writes but block renames.
            _ATOMIC_REPLACE_SUPPORTED = False
            LOGGER.warning(
                "Atomic rename is unavailable in this workspace; using durable direct writes"
            )
            _direct_write(path, content)
            os.unlink(temporary_name)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def _json_text(value: Any) -> str:
    return json.dumps(json_safe(value), indent=2, ensure_ascii=True, sort_keys=False) + "\n"


def _markdown_escape(value: Any) -> str:
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")


class ArtifactWriter:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.output_dir = config.output_dir

    def prepare(self) -> None:
        directories = [
            "manifests",
            "tables",
            "views",
            "functions",
            "procedures",
            "indexes",
            "sequences",
            "samples",
            "docs",
            "logs",
        ]
        for directory in directories:
            (self.output_dir / directory).mkdir(parents=True, exist_ok=True)

    def write_bundle(self, bundle: ExtractionBundle) -> Dict[str, Dict[str, str]]:
        self.prepare()
        artifacts: Dict[str, Dict[str, str]] = {}
        for obj in bundle.objects:
            artifacts[obj.object_id] = self.write_object(obj)
        self._write_catalog(bundle, artifacts)
        self._write_dependency_graph(bundle)
        self._write_database_overview(bundle)
        self._prune_stale_artifacts(artifacts)
        return artifacts

    def write_object(self, obj: DatabaseObject) -> Dict[str, str]:
        directory = OBJECT_DIRECTORIES[obj.object_type]
        base = self.output_dir / directory / obj.file_stem
        result: Dict[str, str] = {}
        overwrite = self.config.output.overwrite_existing

        if self.config.output.write_json:
            path = Path(str(base) + ".json")
            _atomic_write(path, _json_text(obj.to_dict()), overwrite)
            result["json"] = path.relative_to(self.output_dir).as_posix()
        if self.config.output.write_sql:
            path = Path(str(base) + ".sql")
            _atomic_write(path, obj.ddl.rstrip() + "\n", overwrite)
            result["sql"] = path.relative_to(self.output_dir).as_posix()
        if self.config.output.write_markdown:
            path = Path(str(base) + ".md")
            _atomic_write(path, self._object_markdown(obj), overwrite)
            result["markdown"] = path.relative_to(self.output_dir).as_posix()
        if obj.object_type == "table" and self.config.output.write_json:
            sample_path = self.output_dir / "samples" / f"{obj.file_stem}.sample.json"
            sample_payload = {
                "schema_version": obj.to_dict()["schema_version"],
                "object_id": obj.object_id,
                "fully_qualified_name": obj.fully_qualified_name,
                "sample_row": obj.raw.get("sample_row"),
                "sample_row_captured": obj.raw.get("sample_row_captured", False),
                "sample_values_included": obj.raw.get("sample_values_included", False),
                "extracted_at": obj.extracted_at,
            }
            _atomic_write(sample_path, _json_text(sample_payload), overwrite)
            result["sample"] = sample_path.relative_to(self.output_dir).as_posix()
        return result

    def _object_markdown(self, obj: DatabaseObject) -> str:
        lines = [
            f"# {obj.object_type.title()}: `{obj.fully_qualified_name}`",
            "",
            f"- Object ID: `{obj.object_id}`",
            f"- Identity: `{obj.identity}`",
            f"- Source: `{obj.source_database}`",
            f"- Status: `{obj.status}`",
            f"- Extracted: `{obj.extracted_at}`",
            "",
            "## Purpose",
            "",
            obj.enrichment.get("summary") or obj.description or "No database comment is available.",
            "",
        ]
        if obj.object_type == "table":
            lines.extend(
                [
                    "## Columns",
                    "",
                    "| Position | Column | Type | Nullable | Default | Description |",
                    "| ---: | --- | --- | --- | --- | --- |",
                ]
            )
            for column in obj.raw.get("columns", []):
                lines.append(
                    "| {ordinal_position} | `{column_name}` | `{data_type}` | {nullable} | `{default}` | {description} |".format(
                        ordinal_position=column.get("ordinal_position", ""),
                        column_name=_markdown_escape(column.get("column_name")),
                        data_type=_markdown_escape(column.get("data_type")),
                        nullable="yes" if column.get("is_nullable") else "no",
                        default=_markdown_escape(column.get("default_value") or ""),
                        description=_markdown_escape(column.get("description") or ""),
                    )
                )
            lines.extend(["", "## Constraints", ""])
            constraints = obj.raw.get("constraints", [])
            if constraints:
                for constraint in constraints:
                    lines.append(
                        f"- `{constraint.get('constraint_name')}` "
                        f"({constraint.get('constraint_type')}): "
                        f"`{constraint.get('definition')}`"
                    )
            else:
                lines.append("No constraints were found.")
            lines.append("")
        elif obj.object_type in {"function", "procedure"}:
            lines.extend(
                [
                    "## Routine Details",
                    "",
                    f"- Arguments: `{obj.raw.get('arguments') or ''}`",
                    f"- Return type: `{obj.raw.get('return_type') or ''}`",
                    f"- Language: `{obj.raw.get('language') or ''}`",
                    f"- Volatility: `{obj.raw.get('volatility') or ''}`",
                    "",
                ]
            )
        elif obj.object_type == "index":
            lines.extend(
                [
                    "## Index Details",
                    "",
                    f"- Parent table: `{obj.raw.get('table_schema')}.{obj.raw.get('table_name')}`",
                    f"- Columns/expressions: `{', '.join(obj.raw.get('index_columns', []))}`",
                    f"- Unique: `{obj.raw.get('is_unique')}`",
                    f"- Access method: `{obj.raw.get('access_method')}`",
                    "",
                ]
            )
        elif obj.object_type == "sequence":
            lines.extend(
                [
                    "## Sequence Details",
                    "",
                    f"- Data type: `{obj.raw.get('data_type')}`",
                    f"- Increment: `{obj.raw.get('increment')}`",
                    f"- Owned by: `{obj.raw.get('owned_by_schema')}.{obj.raw.get('owned_by_table')}.{obj.raw.get('owned_by_column')}`",
                    "",
                ]
            )

        lines.extend(["## Dependencies", ""])
        if obj.dependencies:
            lines.extend(f"- `{dependency}`" for dependency in obj.dependencies)
        else:
            lines.append("No outgoing dependencies were identified.")
        lines.extend(["", "## Definition", "", "```sql", obj.ddl.rstrip(), "```", ""])
        return "\n".join(lines)

    def _write_catalog(
        self,
        bundle: ExtractionBundle,
        artifacts: Mapping[str, Mapping[str, str]],
    ) -> None:
        entries: List[Dict[str, Any]] = []
        for obj in bundle.objects:
            data = obj.to_dict()
            content_hash = hashlib.sha256(
                _json_text(data).encode("utf-8")
            ).hexdigest()
            entries.append(
                {
                    "object_id": obj.object_id,
                    "object_type": obj.object_type,
                    "schema_name": obj.schema_name,
                    "object_name": obj.object_name,
                    "identity": obj.identity,
                    "fully_qualified_name": obj.fully_qualified_name,
                    "summary": obj.enrichment.get("summary"),
                    "search_text": obj.enrichment.get("search_text"),
                    "business_tags": obj.enrichment.get("business_tags", []),
                    "dependencies": obj.dependencies,
                    "columns": [
                        {
                            "name": column.get("column_name"),
                            "type": column.get("data_type"),
                            "description": column.get("description"),
                        }
                        for column in obj.raw.get("columns", [])
                    ],
                    "content_hash": content_hash,
                    "artifacts": dict(artifacts.get(obj.object_id, {})),
                }
            )
        entries.sort(key=lambda item: (item["object_type"], item["schema_name"], item["identity"]))
        payload = {
            "schema_version": "1.0",
            "source_database": bundle.source_database,
            "source_metadata": bundle.source_metadata,
            "generated_at": utc_timestamp(),
            "object_count": len(entries),
            "counts_by_type": dict(Counter(item["object_type"] for item in entries)),
            "objects": entries,
        }
        filename = Path(self.config.chatbot.catalog_filename).name
        path = self.output_dir / "manifests" / filename
        _atomic_write(path, _json_text(payload), self.config.output.overwrite_existing)

    def _write_dependency_graph(self, bundle: ExtractionBundle) -> None:
        payload = {
            "schema_version": "1.0",
            "source_database": bundle.source_database,
            "generated_at": utc_timestamp(),
            "nodes": [
                {
                    "object_id": obj.object_id,
                    "object_type": obj.object_type,
                    "fully_qualified_name": obj.fully_qualified_name,
                    "identity": obj.identity,
                }
                for obj in bundle.objects
            ],
            "edges": [edge.to_dict() for edge in bundle.edges],
        }
        path = self.output_dir / "manifests" / "dependency-graph.json"
        _atomic_write(path, _json_text(payload), self.config.output.overwrite_existing)

    def write_run_summary(self, summary: Dict[str, Any]) -> None:
        path = self.output_dir / "manifests" / "run-summary.json"
        _atomic_write(path, _json_text(summary), self.config.output.overwrite_existing)

    def _prune_stale_artifacts(
        self, artifacts: Mapping[str, Mapping[str, str]]
    ) -> None:
        if not self.config.output.overwrite_existing:
            return
        expected = {
            relative_path
            for object_artifacts in artifacts.values()
            for relative_path in object_artifacts.values()
        }
        for directory in [*OBJECT_DIRECTORIES.values(), "samples"]:
            folder = self.output_dir / directory
            for path in folder.iterdir():
                if not path.is_file() or path.suffix not in {".json", ".sql", ".md"}:
                    continue
                relative_path = path.relative_to(self.output_dir).as_posix()
                if relative_path not in expected:
                    path.unlink()

    def _write_database_overview(self, bundle: ExtractionBundle) -> None:
        counts = Counter(obj.object_type for obj in bundle.objects)
        lines = [
            "# Database Overview",
            "",
            f"- Source: `{bundle.source_database}`",
            f"- Generated: `{utc_timestamp()}`",
            f"- Objects: `{len(bundle.objects)}`",
            f"- Dependency edges: `{len(bundle.edges)}`",
            "",
            "## Inventory",
            "",
            "| Object type | Count |",
            "| --- | ---: |",
        ]
        for object_type in sorted(counts):
            lines.append(f"| {object_type} | {counts[object_type]} |")
        lines.extend(["", "## Schemas", ""])
        for schema in sorted({obj.schema_name for obj in bundle.objects}):
            lines.append(f"- `{schema}`")
        lines.append("")
        path = self.output_dir / "docs" / "database-overview.md"
        _atomic_write(
            path,
            "\n".join(lines),
            self.config.output.overwrite_existing,
        )
