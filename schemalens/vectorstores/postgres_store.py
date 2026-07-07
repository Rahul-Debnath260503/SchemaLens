from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
import psycopg2
from psycopg2 import sql
from psycopg2.extras import Json, RealDictCursor, execute_values

from schemalens.config import SchemaLensSettings
from schemalens.embeddings import normalize_vectors
from schemalens.errors import KnowledgeBaseError
from schemalens.models import KnowledgeChunk, SearchHit
from schemalens.vectorstores.base import VectorStore


def _vector_literal(value: np.ndarray) -> str:
    vector = np.asarray(value, dtype="float32").reshape(-1)
    return "[" + ",".join(format(float(item), ".9g") for item in vector) + "]"


class PostgresVectorStore(VectorStore):
    def __init__(self, settings: SchemaLensSettings) -> None:
        self.settings = settings
        self.schema = settings.postgres_vector_schema
        self.table = settings.postgres_vector_table
        self.manifest_table = f"{self.table}_manifest"

    def _connect(self):
        if not self.settings.postgres_vector_dsn:
            raise KnowledgeBaseError("POSTGRES_VECTOR_DSN is not configured")
        try:
            return psycopg2.connect(
                self.settings.postgres_vector_dsn,
                connect_timeout=min(self.settings.request_timeout, 30),
                application_name="SchemaLens",
            )
        except psycopg2.Error as exc:
            raise KnowledgeBaseError(f"Cannot connect to pgvector database: {exc}") from exc

    def _qualified(self, name: str) -> sql.Composed:
        return sql.SQL("{}.{}").format(sql.Identifier(self.schema), sql.Identifier(name))

    def build(
        self,
        chunks: Sequence[KnowledgeChunk],
        embeddings: np.ndarray,
        manifest: Dict[str, Any],
    ) -> None:
        if len(chunks) != len(embeddings) or not chunks:
            raise KnowledgeBaseError("Chunk and embedding counts must match and be non-zero")
        vectors = normalize_vectors(embeddings)
        dimension = int(vectors.shape[1])
        connection = self._connect()
        try:
            with connection:
                with connection.cursor() as cursor:
                    if self.settings.postgres_vector_auto_create_extension:
                        cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
                    cursor.execute(
                        "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
                    )
                    if not cursor.fetchone():
                        raise KnowledgeBaseError(
                            "The pgvector extension is not installed. Install it and run "
                            "CREATE EXTENSION vector, or enable POSTGRES_VECTOR_AUTO_CREATE_EXTENSION."
                        )
                    cursor.execute(
                        sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
                            sql.Identifier(self.schema)
                        )
                    )
                    cursor.execute(
                        sql.SQL(
                            """
                            CREATE TABLE IF NOT EXISTS {} (
                                collection text NOT NULL,
                                chunk_id text NOT NULL,
                                object_id text NOT NULL,
                                source_database text NOT NULL,
                                object_type text NOT NULL,
                                schema_name text NOT NULL,
                                object_name text NOT NULL,
                                identity text NOT NULL,
                                title text NOT NULL,
                                content text NOT NULL,
                                content_hash text NOT NULL,
                                metadata jsonb NOT NULL,
                                embedding vector({}) NOT NULL,
                                updated_at timestamptz NOT NULL DEFAULT now(),
                                PRIMARY KEY (collection, chunk_id)
                            )
                            """
                        ).format(self._qualified(self.table), sql.Literal(dimension))
                    )
                    cursor.execute(
                        sql.SQL(
                            """
                            CREATE TABLE IF NOT EXISTS {} (
                                collection text PRIMARY KEY,
                                manifest jsonb NOT NULL,
                                updated_at timestamptz NOT NULL DEFAULT now()
                            )
                            """
                        ).format(self._qualified(self.manifest_table))
                    )
                    cursor.execute(
                        sql.SQL(
                            "SELECT format_type(a.atttypid, a.atttypmod) "
                            "FROM pg_attribute a "
                            "WHERE a.attrelid = {}::regclass AND a.attname = 'embedding'"
                        ).format(sql.Literal(f"{self.schema}.{self.table}"))
                    )
                    type_row = cursor.fetchone()
                    expected_type = f"vector({dimension})"
                    if not type_row or type_row[0] != expected_type:
                        raise KnowledgeBaseError(
                            f"Existing pgvector column is {type_row[0] if type_row else 'missing'}, "
                            f"but the embedding model requires {expected_type}. Use a new table "
                            "name or recreate the SchemaLens table."
                        )
                    cursor.execute(
                        sql.SQL("DELETE FROM {} WHERE collection = %s").format(
                            self._qualified(self.table)
                        ),
                        (self.settings.collection,),
                    )
                    rows = [
                        (
                            self.settings.collection,
                            chunk.chunk_id,
                            chunk.object_id,
                            chunk.source_database,
                            chunk.object_type,
                            chunk.schema_name,
                            chunk.object_name,
                            chunk.identity,
                            chunk.title,
                            chunk.text,
                            chunk.content_hash,
                            Json(chunk.metadata),
                            _vector_literal(vector),
                        )
                        for chunk, vector in zip(chunks, vectors)
                    ]
                    insert = sql.SQL(
                        """
                        INSERT INTO {} (
                            collection, chunk_id, object_id, source_database,
                            object_type, schema_name, object_name, identity,
                            title, content, content_hash, metadata, embedding
                        ) VALUES %s
                        """
                    ).format(self._qualified(self.table))
                    execute_values(
                        cursor,
                        insert.as_string(connection),
                        rows,
                        template=(
                            "(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)"
                        ),
                        page_size=250,
                    )
                    cursor.execute(
                        sql.SQL(
                            "INSERT INTO {} (collection, manifest) VALUES (%s, %s) "
                            "ON CONFLICT (collection) DO UPDATE SET manifest = EXCLUDED.manifest, "
                            "updated_at = now()"
                        ).format(self._qualified(self.manifest_table)),
                        (self.settings.collection, Json(manifest)),
                    )
                    index_name = f"{self.table}_embedding_hnsw"[:63]
                    cursor.execute(
                        sql.SQL(
                            "CREATE INDEX IF NOT EXISTS {} ON {} "
                            "USING hnsw (embedding vector_cosine_ops)"
                        ).format(
                            sql.Identifier(index_name),
                            self._qualified(self.table),
                        )
                    )
        except psycopg2.Error as exc:
            raise KnowledgeBaseError(f"pgvector indexing failed: {exc}") from exc
        finally:
            connection.close()

    def search(
        self,
        query_embedding: np.ndarray,
        limit: int,
        source_databases: Optional[Set[str]] = None,
    ) -> List[SearchHit]:
        vector = normalize_vectors(np.asarray(query_embedding, dtype="float32"))[0]
        connection = self._connect()
        try:
            with connection.cursor(cursor_factory=RealDictCursor) as cursor:
                source_filter = (
                    sql.SQL("AND source_database = ANY(%s)")
                    if source_databases
                    else sql.SQL("")
                )
                params: List[Any] = [
                    _vector_literal(vector),
                    self.settings.collection,
                ]
                if source_databases:
                    params.append(sorted(source_databases))
                params.extend([_vector_literal(vector), limit])
                cursor.execute(
                    sql.SQL(
                        """
                        SELECT chunk_id, object_id, source_database, object_type,
                               schema_name, object_name, identity, title,
                               content, content_hash, metadata,
                               1 - (embedding <=> %s::vector) AS score
                        FROM {}
                        WHERE collection = %s
                        {}
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                        """
                    ).format(self._qualified(self.table), source_filter),
                    params,
                )
                rows = [dict(row) for row in cursor.fetchall()]
        except psycopg2.Error as exc:
            raise KnowledgeBaseError(f"pgvector search failed: {exc}") from exc
        finally:
            connection.close()
        return [
            SearchHit(
                chunk=KnowledgeChunk(
                    chunk_id=row["chunk_id"],
                    object_id=row["object_id"],
                    source_database=row["source_database"],
                    object_type=row["object_type"],
                    schema_name=row["schema_name"],
                    object_name=row["object_name"],
                    identity=row["identity"],
                    title=row["title"],
                    text=row["content"],
                    content_hash=row["content_hash"],
                    metadata=row["metadata"],
                ),
                score=float(row["score"]),
                vector_score=float(row["score"]),
                retrieval_reason="semantic",
            )
            for row in rows
        ]

    def manifest(self) -> Dict[str, Any]:
        connection = self._connect()
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    sql.SQL(
                        "SELECT manifest FROM {} WHERE collection = %s"
                    ).format(self._qualified(self.manifest_table)),
                    (self.settings.collection,),
                )
                row = cursor.fetchone()
                return row[0] if row else {}
        except psycopg2.Error:
            return {}
        finally:
            connection.close()
