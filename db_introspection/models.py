from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID


SCHEMA_VERSION = "1.0"


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, bytes):
        return "\\x" + value.hex()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def stable_object_id(
    source_database: str,
    schema_name: str,
    object_type: str,
    identity: str,
) -> str:
    raw = json.dumps(
        [source_database, schema_name, object_type, identity],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{object_type}:{schema_name}.{identity}:{digest}"


def safe_file_stem(schema_name: str, object_name: str, identity: str = "") -> str:
    base = f"{schema_name}.{object_name}"
    base = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base).rstrip(". ")
    if identity and identity != object_name:
        suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:10]
        base = f"{base}__{suffix}"
    return base


@dataclass
class DependencyEdge:
    source_id: str
    target_id: str
    relationship: str
    discovered_via: str
    confidence: str = "high"
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return json_safe(asdict(self))


@dataclass
class ExtractionIssue:
    severity: str
    stage: str
    message: str
    object_id: Optional[str] = None
    exception_type: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DatabaseObject:
    object_type: str
    schema_name: str
    object_name: str
    identity: str
    source_database: str
    ddl: str = ""
    description: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)
    enrichment: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    extracted_at: str = field(default_factory=utc_timestamp)
    status: str = "success"
    error: Optional[str] = None
    object_id: str = ""

    def __post_init__(self) -> None:
        if not self.object_id:
            self.object_id = stable_object_id(
                self.source_database,
                self.schema_name,
                self.object_type,
                self.identity,
            )

    @property
    def fully_qualified_name(self) -> str:
        return f"{self.schema_name}.{self.object_name}"

    @property
    def file_stem(self) -> str:
        return safe_file_stem(self.schema_name, self.object_name, self.identity)

    def to_dict(self) -> Dict[str, Any]:
        return json_safe(
            {
                "schema_version": SCHEMA_VERSION,
                "object_id": self.object_id,
                "object_type": self.object_type,
                "schema_name": self.schema_name,
                "object_name": self.object_name,
                "identity": self.identity,
                "fully_qualified_name": self.fully_qualified_name,
                "source_database": self.source_database,
                "ddl": self.ddl,
                "description": self.description,
                "dependencies": sorted(set(self.dependencies)),
                "raw": self.raw,
                "enrichment": self.enrichment,
                "extracted_at": self.extracted_at,
                "status": self.status,
                "error": self.error,
            }
        )


@dataclass
class ExtractionBundle:
    source_database: str
    source_metadata: Dict[str, Any]
    objects: List[DatabaseObject] = field(default_factory=list)
    edges: List[DependencyEdge] = field(default_factory=list)
    issues: List[ExtractionIssue] = field(default_factory=list)

    def object_map(self) -> Dict[str, DatabaseObject]:
        return {obj.object_id: obj for obj in self.objects}

    def add_edge(self, edge: DependencyEdge) -> None:
        key = (edge.source_id, edge.target_id, edge.relationship)
        existing = {
            (item.source_id, item.target_id, item.relationship) for item in self.edges
        }
        if edge.source_id != edge.target_id and key not in existing:
            self.edges.append(edge)
