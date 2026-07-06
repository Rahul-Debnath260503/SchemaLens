from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from db_introspection.models import DatabaseObject, DependencyEdge


def _words(value: str) -> List[str]:
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    return [
        item.lower()
        for item in re.split(r"[^A-Za-z0-9]+", expanded)
        if len(item) > 1 and not item.isdigit()
    ]


def _table_role(obj: DatabaseObject) -> Tuple[str, str]:
    name = obj.object_name.lower()
    if any(token in name for token in ("stage", "stg_", "_stg", "temp", "import")):
        return "staging_table", "medium"
    if any(token in name for token in ("audit", "history", "_log", "log_")):
        return "audit_or_history_table", "medium"
    foreign_keys = obj.raw.get("foreign_keys", [])
    estimated_rows = obj.raw.get("estimated_rows") or 0
    if len(foreign_keys) >= 2 and estimated_rows > 1000:
        return "fact_or_transaction_table", "low"
    if estimated_rows < 1000 and len(foreign_keys) <= 1:
        return "lookup_or_reference_table", "low"
    return "general_table", "low"


def _summary(obj: DatabaseObject) -> str:
    if obj.description:
        return str(obj.description).strip()
    if obj.object_type == "table":
        columns = obj.raw.get("columns", [])
        role, _ = _table_role(obj)
        return (
            f"Table {obj.fully_qualified_name} with {len(columns)} columns; "
            f"inferred role: {role.replace('_', ' ')}."
        )
    if obj.object_type == "view":
        return (
            f"{str(obj.raw.get('view_kind', 'regular')).title()} view "
            f"{obj.fully_qualified_name}."
        )
    if obj.object_type in {"function", "procedure"}:
        arguments = obj.raw.get("arguments") or "no arguments"
        result = obj.raw.get("return_type")
        suffix = f" returning {result}" if result else ""
        return f"{obj.object_type.title()} {obj.identity} with {arguments}{suffix}."
    if obj.object_type == "index":
        return (
            f"Index {obj.fully_qualified_name} on "
            f"{obj.raw.get('table_schema')}.{obj.raw.get('table_name')}."
        )
    if obj.object_type == "sequence":
        return f"Sequence {obj.fully_qualified_name} used for generated numeric values."
    return f"Database {obj.object_type} {obj.fully_qualified_name}."


def _search_text(obj: DatabaseObject, summary: str) -> str:
    parts = [
        obj.object_type,
        obj.schema_name,
        obj.object_name,
        obj.identity,
        summary,
        obj.description or "",
    ]
    if obj.object_type == "table":
        for column in obj.raw.get("columns", []):
            parts.extend(
                [
                    str(column.get("column_name", "")),
                    str(column.get("data_type", "")),
                    str(column.get("description") or ""),
                ]
            )
    if obj.object_type in {"view", "function", "procedure"}:
        parts.append(obj.ddl)
    return "\n".join(item.strip() for item in parts if item and item.strip())


def infer_textual_dependencies(
    objects: Sequence[DatabaseObject], existing_edges: Sequence[DependencyEdge]
) -> List[DependencyEdge]:
    candidates = [
        obj
        for obj in objects
        if obj.object_type in {"table", "view", "function", "procedure", "sequence"}
    ]
    by_name: Dict[str, List[DatabaseObject]] = defaultdict(list)
    for candidate in candidates:
        by_name[candidate.object_name.lower()].append(candidate)
    name_counts = Counter(obj.object_name.lower() for obj in candidates)
    existing = {(edge.source_id, edge.target_id) for edge in existing_edges}
    inferred: List[DependencyEdge] = []
    for source in objects:
        if source.object_type not in {"view", "function", "procedure"}:
            continue
        text = source.ddl.lower()
        identifiers = {
            (quoted or plain).replace('""', '"').lower()
            for quoted, plain in re.findall(
                r'"((?:[^"]|"")+)"|([A-Za-z_][A-Za-z0-9_$]*)',
                source.ddl,
            )
        }
        possible_targets = {
            target.object_id: target
            for identifier in identifiers
            for target in by_name.get(identifier, [])
        }
        for target in possible_targets.values():
            if source.object_id == target.object_id:
                continue
            qualified_patterns = (
                f"{target.schema_name.lower()}.{target.object_name.lower()}",
                f'"{target.schema_name.lower()}"."{target.object_name.lower()}"',
            )
            qualified_match = any(pattern in text for pattern in qualified_patterns)
            unqualified_match = False
            if name_counts[target.object_name.lower()] == 1:
                unqualified_match = bool(
                    re.search(
                        r"(?<![A-Za-z0-9_])"
                        + re.escape(target.object_name.lower())
                        + r"(?![A-Za-z0-9_])",
                        text,
                    )
                )
            if (qualified_match or unqualified_match) and (
                source.object_id,
                target.object_id,
            ) not in existing:
                inferred.append(
                    DependencyEdge(
                        source_id=source.object_id,
                        target_id=target.object_id,
                        relationship="textual_reference",
                        discovered_via="definition_text",
                        confidence="medium" if qualified_match else "low",
                    )
                )
    return inferred


def enrich_objects(
    objects: Sequence[DatabaseObject], edges: Sequence[DependencyEdge]
) -> None:
    outgoing: Dict[str, Set[str]] = defaultdict(set)
    incoming: Dict[str, Set[str]] = defaultdict(set)
    for edge in edges:
        outgoing[edge.source_id].add(edge.target_id)
        incoming[edge.target_id].add(edge.source_id)

    for obj in objects:
        summary = _summary(obj)
        words = _words(
            " ".join(
                [
                    obj.schema_name,
                    obj.object_name,
                    obj.description or "",
                    " ".join(
                        str(column.get("column_name", ""))
                        for column in obj.raw.get("columns", [])
                    ),
                ]
            )
        )
        tags = sorted(set(words))[:50]
        inference: Dict[str, object] = {}
        if obj.object_type == "table":
            role, confidence = _table_role(obj)
            inference = {
                "likely_role": role,
                "confidence": confidence,
                "is_inferred": True,
            }
        obj.dependencies = sorted(outgoing[obj.object_id])
        obj.enrichment = {
            "summary": summary,
            "search_text": _search_text(obj, summary),
            "business_tags": tags,
            "inference": inference,
            "related_objects": {
                "depends_on": sorted(outgoing[obj.object_id]),
                "referenced_by": sorted(incoming[obj.object_id]),
            },
        }
