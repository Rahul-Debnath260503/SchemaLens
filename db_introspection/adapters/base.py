from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Sequence

from db_introspection.models import DatabaseObject, DependencyEdge, ExtractionIssue


class DatabaseAdapter(ABC):
    """Contract implemented by each database engine."""

    @abstractmethod
    def connect(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def server_metadata(self) -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def discover_schemas(self) -> List[str]:
        raise NotImplementedError

    @abstractmethod
    def extract_tables(
        self, schemas: Sequence[str]
    ) -> tuple[List[DatabaseObject], List[ExtractionIssue]]:
        raise NotImplementedError

    @abstractmethod
    def extract_views(
        self, schemas: Sequence[str]
    ) -> tuple[List[DatabaseObject], List[ExtractionIssue]]:
        raise NotImplementedError

    @abstractmethod
    def extract_routines(
        self, schemas: Sequence[str]
    ) -> tuple[List[DatabaseObject], List[ExtractionIssue]]:
        raise NotImplementedError

    @abstractmethod
    def extract_indexes(
        self, schemas: Sequence[str]
    ) -> tuple[List[DatabaseObject], List[ExtractionIssue]]:
        raise NotImplementedError

    @abstractmethod
    def extract_sequences(
        self, schemas: Sequence[str]
    ) -> tuple[List[DatabaseObject], List[ExtractionIssue]]:
        raise NotImplementedError

    @abstractmethod
    def extract_dependencies(
        self, objects: Sequence[DatabaseObject]
    ) -> tuple[List[DependencyEdge], List[ExtractionIssue]]:
        raise NotImplementedError

    def __enter__(self) -> "DatabaseAdapter":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
