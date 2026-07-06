from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

from db_introspection.errors import ValidationError
from db_introspection.models import DatabaseObject, DependencyEdge


DDL_REQUIRED_TYPES = {"table", "view", "function", "procedure", "index", "sequence"}


def validate_bundle(
    objects: Sequence[DatabaseObject], edges: Sequence[DependencyEdge]
) -> List[str]:
    warnings: List[str] = []
    ids = [obj.object_id for obj in objects]
    duplicate_ids = [key for key, count in Counter(ids).items() if count > 1]
    if duplicate_ids:
        raise ValidationError(
            f"Duplicate normalized object IDs found: {', '.join(duplicate_ids[:5])}"
        )

    object_ids = set(ids)
    for obj in objects:
        if obj.object_type in DDL_REQUIRED_TYPES and not obj.ddl.strip():
            warnings.append(f"DDL is empty for {obj.object_id}")
        if obj.object_type == "table" and not obj.raw.get("columns"):
            warnings.append(f"No columns were extracted for {obj.object_id}")
    for edge in edges:
        if edge.source_id not in object_ids or edge.target_id not in object_ids:
            raise ValidationError(
                f"Dependency edge references an unknown object: "
                f"{edge.source_id} -> {edge.target_id}"
            )
    return warnings


def validate_output(
    output_dir: Path, catalog_filename: str = "catalog.json"
) -> Dict[str, object]:
    catalog_path = output_dir / "manifests" / Path(catalog_filename).name
    graph_path = output_dir / "manifests" / "dependency-graph.json"
    if not catalog_path.is_file():
        raise ValidationError(f"Catalog manifest not found: {catalog_path}")
    if not graph_path.is_file():
        raise ValidationError(f"Dependency graph not found: {graph_path}")

    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Generated manifest is not valid JSON: {exc}") from exc

    entries = catalog.get("objects", [])
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    catalog_ids = {entry.get("object_id") for entry in entries}
    node_ids = {node.get("object_id") for node in nodes}
    if catalog_ids != node_ids:
        raise ValidationError("Catalog objects and dependency graph nodes do not match")
    invalid_edges = [
        edge
        for edge in edges
        if edge.get("source_id") not in node_ids or edge.get("target_id") not in node_ids
    ]
    if invalid_edges:
        raise ValidationError(f"Dependency graph contains {len(invalid_edges)} invalid edges")

    missing_files: List[str] = []
    for entry in entries:
        for relative_path in entry.get("artifacts", {}).values():
            if relative_path and not (output_dir / relative_path).is_file():
                missing_files.append(relative_path)
    if missing_files:
        raise ValidationError(
            f"Generated catalog references {len(missing_files)} missing files"
        )
    return {
        "valid": True,
        "object_count": len(entries),
        "edge_count": len(edges),
        "missing_files": [],
    }
