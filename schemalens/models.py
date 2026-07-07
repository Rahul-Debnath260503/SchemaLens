from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


@dataclass
class KnowledgeChunk:
    chunk_id: str
    object_id: str
    source_database: str
    object_type: str
    schema_name: str
    object_name: str
    identity: str
    title: str
    text: str
    content_hash: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "KnowledgeChunk":
        return cls(**value)


@dataclass
class SearchHit:
    chunk: KnowledgeChunk
    score: float
    vector_score: float = 0.0
    lexical_score: float = 0.0
    retrieval_reason: str = "semantic"


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)

    @field_validator("content")
    @classmethod
    def clean_content(cls, value: str) -> str:
        return value.strip()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: List[ChatMessage] = Field(default_factory=list, max_length=30)
    database_scope: Optional[str] = Field(default=None, max_length=220)
    request_id: Optional[str] = Field(
        default=None,
        min_length=8,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    @field_validator("message")
    @classmethod
    def clean_message(cls, value: str) -> str:
        return value.strip()

    @field_validator("database_scope")
    @classmethod
    def clean_database_scope(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned or cleaned.lower() in {"all", "__all__", "all databases"}:
            return None
        return cleaned


class SourceEvidence(BaseModel):
    object_id: str
    source_database: str
    object_type: str
    fully_qualified_name: str
    identity: str
    excerpt: str
    score: float
    retrieval_reason: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceEvidence]
    provider: str
    model: str
    vector_backend: str
    elapsed_ms: int


class IndexResponse(BaseModel):
    status: str
    backend: str
    collection: str
    catalog_count: int
    object_count: int
    chunk_count: int
    embedding_dimension: int
    fingerprint: str
