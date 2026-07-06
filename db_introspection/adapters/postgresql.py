from __future__ import annotations

import logging
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import psycopg2
from psycopg2 import sql
from psycopg2.extras import RealDictCursor

from db_introspection.adapters.base import DatabaseAdapter
from db_introspection.config import AppConfig, SYSTEM_SCHEMAS
from db_introspection.errors import ConnectionError
from db_introspection.models import (
    DatabaseObject,
    DependencyEdge,
    ExtractionIssue,
)


LOGGER = logging.getLogger(__name__)


def quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def quote_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def qualified_name(schema_name: str, object_name: str) -> str:
    return f"{quote_identifier(schema_name)}.{quote_identifier(object_name)}"


class PostgreSQLAdapter(DatabaseAdapter):
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.connection: Any = None

    def connect(self) -> None:
        settings = self.config.database
        last_error: Optional[Exception] = None
        for attempt in range(1, 4):
            try:
                self.connection = psycopg2.connect(
                    host=settings.host,
                    port=settings.port,
                    dbname=settings.dbname,
                    user=settings.user,
                    password=settings.password,
                    sslmode=settings.sslmode,
                    connect_timeout=settings.connect_timeout,
                    application_name=settings.application_name,
                )
                self.connection.set_session(readonly=True, autocommit=True)
                with self.connection.cursor() as cursor:
                    cursor.execute(
                        "SET statement_timeout = %s",
                        (settings.statement_timeout_ms,),
                    )
                    cursor.execute("SET lock_timeout = '10s'")
                LOGGER.info(
                    "Connected to PostgreSQL profile=%s database=%s",
                    settings.profile,
                    settings.dbname,
                )
                return
            except psycopg2.Error as exc:
                last_error = exc
                LOGGER.warning(
                    "Connection attempt %s of 3 failed: %s",
                    attempt,
                    exc.__class__.__name__,
                )
                if attempt < 3:
                    time.sleep(0.5 * (2 ** (attempt - 1)))
        raise ConnectionError(
            "Could not connect to PostgreSQL after 3 attempts. "
            "Check network access, credentials, SSL mode, and server availability."
        ) from last_error

    def close(self) -> None:
        if self.connection is not None and not self.connection.closed:
            self.connection.close()
            LOGGER.info("PostgreSQL connection closed")

    def _fetch_all(
        self, query: str, parameters: Optional[Sequence[Any]] = None
    ) -> List[Dict[str, Any]]:
        if self.connection is None or self.connection.closed:
            raise ConnectionError("PostgreSQL connection is not open")
        with self.connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(query, parameters)
            return [dict(row) for row in cursor.fetchall()]

    def _fetch_one(
        self, query: Any, parameters: Optional[Sequence[Any]] = None
    ) -> Optional[Dict[str, Any]]:
        if self.connection is None or self.connection.closed:
            raise ConnectionError("PostgreSQL connection is not open")
        with self.connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(query, parameters)
            row = cursor.fetchone()
            return dict(row) if row else None

    def server_metadata(self) -> Dict[str, Any]:
        row = self._fetch_one(
            """
            SELECT current_database() AS database_name,
                   current_user AS connected_user,
                   version() AS server_version,
                   current_setting('server_version_num')::integer AS server_version_num,
                   current_setting('transaction_read_only') AS transaction_read_only
            """
        )
        return row or {}

    def discover_schemas(self) -> List[str]:
        requested = self.config.introspection.schemas
        query = """
            SELECT nspname AS schema_name
            FROM pg_catalog.pg_namespace
            WHERE (%s OR (
                nspname <> ALL(%s)
                AND nspname NOT LIKE 'pg_temp_%%'
                AND nspname NOT LIKE 'pg_toast_temp_%%'
            ))
              AND (cardinality(%s::text[]) = 0 OR nspname = ANY(%s::text[]))
            ORDER BY nspname
        """
        rows = self._fetch_all(
            query,
            (
                self.config.introspection.include_system_schemas,
                list(SYSTEM_SCHEMAS),
                requested,
                requested,
            ),
        )
        return [str(row["schema_name"]) for row in rows]

    def extract_tables(
        self, schemas: Sequence[str]
    ) -> Tuple[List[DatabaseObject], List[ExtractionIssue]]:
        objects: List[DatabaseObject] = []
        issues: List[ExtractionIssue] = []
        rows = self._fetch_all(
            """
            SELECT c.oid AS catalog_oid,
                   n.nspname AS schema_name,
                   c.relname AS object_name,
                   c.relkind,
                   c.relpersistence,
                   c.relispartition,
                   pn.nspname AS parent_schema,
                   pc.relname AS parent_table,
                   pg_catalog.pg_get_expr(c.relpartbound, c.oid, true) AS partition_bound,
                   c.reltuples::bigint AS estimated_rows,
                   pg_catalog.obj_description(c.oid, 'pg_class') AS description,
                   pg_catalog.pg_get_userbyid(c.relowner) AS owner_name,
                   t.spcname AS tablespace_name
            FROM pg_catalog.pg_class c
            JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
            LEFT JOIN pg_catalog.pg_inherits inh ON inh.inhrelid = c.oid
            LEFT JOIN pg_catalog.pg_class pc ON pc.oid = inh.inhparent
            LEFT JOIN pg_catalog.pg_namespace pn ON pn.oid = pc.relnamespace
            LEFT JOIN pg_catalog.pg_tablespace t ON t.oid = c.reltablespace
            WHERE c.relkind IN ('r', 'p')
              AND n.nspname = ANY(%s::text[])
            ORDER BY n.nspname, c.relname
            """,
            (list(schemas),),
        )
        for table in rows:
            try:
                obj, table_issues = self._extract_table(table)
                objects.append(obj)
                issues.extend(table_issues)
            except psycopg2.Error as exc:
                object_name = f"{table['schema_name']}.{table['object_name']}"
                LOGGER.exception("Failed to extract table %s", object_name)
                issues.append(
                    ExtractionIssue(
                        severity="error",
                        stage="tables",
                        message=f"Could not extract table {object_name}: {exc}",
                        exception_type=exc.__class__.__name__,
                    )
                )
        return objects, issues

    def _extract_table(
        self, table: Dict[str, Any]
    ) -> Tuple[DatabaseObject, List[ExtractionIssue]]:
        oid = table["catalog_oid"]
        columns = self._fetch_all(
            """
            SELECT a.attnum AS ordinal_position,
                   a.attname AS column_name,
                   pg_catalog.format_type(a.atttypid, a.atttypmod) AS data_type,
                   tn.nspname AS type_schema,
                   typ.typname AS native_type_name,
                   NOT a.attnotnull AS is_nullable,
                   pg_catalog.pg_get_expr(ad.adbin, ad.adrelid) AS default_value,
                   a.attidentity AS identity_kind,
                   a.attgenerated AS generated_kind,
                   coll.collname AS collation_name,
                   pg_catalog.col_description(a.attrelid, a.attnum) AS description
            FROM pg_catalog.pg_attribute a
            JOIN pg_catalog.pg_type typ ON typ.oid = a.atttypid
            JOIN pg_catalog.pg_namespace tn ON tn.oid = typ.typnamespace
            LEFT JOIN pg_catalog.pg_attrdef ad
                   ON ad.adrelid = a.attrelid AND ad.adnum = a.attnum
            LEFT JOIN pg_catalog.pg_collation coll ON coll.oid = a.attcollation
            WHERE a.attrelid = %s
              AND a.attnum > 0
              AND NOT a.attisdropped
            ORDER BY a.attnum
            """,
            (oid,),
        )
        constraints = self._fetch_all(
            """
            SELECT con.oid AS catalog_oid,
                   con.conname AS constraint_name,
                   con.contype AS constraint_type_code,
                   CASE con.contype
                       WHEN 'p' THEN 'primary_key'
                       WHEN 'f' THEN 'foreign_key'
                       WHEN 'u' THEN 'unique'
                       WHEN 'c' THEN 'check'
                       WHEN 'x' THEN 'exclusion'
                       ELSE con.contype::text
                   END AS constraint_type,
                   pg_catalog.pg_get_constraintdef(con.oid, true) AS definition,
                   ARRAY(
                       SELECT att.attname
                       FROM unnest(con.conkey) WITH ORDINALITY AS keys(attnum, ord)
                       JOIN pg_catalog.pg_attribute att
                         ON att.attrelid = con.conrelid AND att.attnum = keys.attnum
                       ORDER BY keys.ord
                   ) AS columns,
                   rn.nspname AS referenced_schema,
                   rc.relname AS referenced_table,
                   ARRAY(
                       SELECT att.attname
                       FROM unnest(con.confkey) WITH ORDINALITY AS keys(attnum, ord)
                       JOIN pg_catalog.pg_attribute att
                         ON att.attrelid = con.confrelid AND att.attnum = keys.attnum
                       ORDER BY keys.ord
                   ) AS referenced_columns
            FROM pg_catalog.pg_constraint con
            LEFT JOIN pg_catalog.pg_class rc ON rc.oid = con.confrelid
            LEFT JOIN pg_catalog.pg_namespace rn ON rn.oid = rc.relnamespace
            WHERE con.conrelid = %s
            ORDER BY con.contype, con.conname
            """,
            (oid,),
        )
        partition = self._fetch_one(
            "SELECT pg_catalog.pg_get_partkeydef(%s) AS partition_key", (oid,)
        )
        partition_key = partition.get("partition_key") if partition else None
        ddl = self._build_table_ddl(table, columns, constraints, partition_key)
        primary_key = next(
            (item for item in constraints if item["constraint_type"] == "primary_key"),
            None,
        )

        issues: List[ExtractionIssue] = []
        sample_row: Optional[Dict[str, Any]] = None
        if self.config.introspection.sample_row_limit == 1:
            try:
                sample_row = self._sample_row(
                    str(table["schema_name"]),
                    str(table["object_name"]),
                    list(primary_key["columns"]) if primary_key else [],
                )
            except psycopg2.Error as exc:
                name = f"{table['schema_name']}.{table['object_name']}"
                issues.append(
                    ExtractionIssue(
                        severity="warning",
                        stage="samples",
                        message=f"Sample row unavailable for {name}: {exc}",
                        exception_type=exc.__class__.__name__,
                    )
                )

        raw = {
            "catalog_class": "pg_class",
            "catalog_oid": oid,
            "table_kind": "partitioned" if table["relkind"] == "p" else "ordinary",
            "persistence": {
                "p": "permanent",
                "u": "unlogged",
                "t": "temporary",
            }.get(table["relpersistence"], table["relpersistence"]),
            "is_partition": table["relispartition"],
            "partition_key": partition_key,
            "parent_schema": table.get("parent_schema"),
            "parent_table": table.get("parent_table"),
            "partition_bound": table.get("partition_bound"),
            "owner": table["owner_name"],
            "tablespace": table["tablespace_name"],
            "estimated_rows": table["estimated_rows"],
            "columns": columns,
            "constraints": constraints,
            "primary_key": primary_key,
            "foreign_keys": [
                item for item in constraints if item["constraint_type"] == "foreign_key"
            ],
            "unique_constraints": [
                item for item in constraints if item["constraint_type"] == "unique"
            ],
            "check_constraints": [
                item for item in constraints if item["constraint_type"] == "check"
            ],
            "sample_row": (
                sample_row if self.config.output.include_sensitive_samples else None
            ),
            "sample_row_captured": sample_row is not None,
            "sample_values_included": self.config.output.include_sensitive_samples,
            "sample_selection_strategy": (
                "primary_key_order" if primary_key else "physical_first_row"
            ),
        }
        obj = DatabaseObject(
            object_type="table",
            schema_name=str(table["schema_name"]),
            object_name=str(table["object_name"]),
            identity=str(table["object_name"]),
            source_database=self.config.database.source_database,
            ddl=ddl,
            description=table["description"],
            raw=raw,
        )
        for issue in issues:
            issue.object_id = obj.object_id
        return obj, issues

    def _sample_row(
        self,
        schema_name: str,
        table_name: str,
        primary_key_columns: Sequence[str],
    ) -> Optional[Dict[str, Any]]:
        if primary_key_columns:
            order_parts = [
                sql.SQL("{} NULLS LAST").format(sql.Identifier(column))
                for column in primary_key_columns
            ]
            order_by = sql.SQL(", ").join(order_parts)
            query = sql.SQL(
                "SELECT row_to_json(sample_row) AS sample_row "
                "FROM (SELECT * FROM {}.{} ORDER BY {} LIMIT 1) AS sample_row"
            ).format(
                sql.Identifier(schema_name),
                sql.Identifier(table_name),
                order_by,
            )
        else:
            # A physical first row avoids sorting an entire keyless table.
            query = sql.SQL(
                "SELECT row_to_json(sample_row) AS sample_row "
                "FROM (SELECT * FROM {}.{} LIMIT 1) AS sample_row"
            ).format(sql.Identifier(schema_name), sql.Identifier(table_name))
        row = self._fetch_one(query)
        return row.get("sample_row") if row else None

    def _build_table_ddl(
        self,
        table: Dict[str, Any],
        columns: Sequence[Dict[str, Any]],
        constraints: Sequence[Dict[str, Any]],
        partition_key: Optional[str],
    ) -> str:
        if (
            table.get("relispartition")
            and table.get("parent_schema")
            and table.get("parent_table")
            and table.get("partition_bound")
        ):
            ddl = (
                f"CREATE TABLE {qualified_name(str(table['schema_name']), str(table['object_name']))} "
                f"PARTITION OF {qualified_name(str(table['parent_schema']), str(table['parent_table']))} "
                f"{table['partition_bound']};"
            )
            return self._append_table_comments(ddl, table, columns)

        definitions: List[str] = []
        for column in columns:
            parts = [quote_identifier(str(column["column_name"])), str(column["data_type"])]
            if column.get("collation_name"):
                parts.extend(["COLLATE", quote_identifier(str(column["collation_name"]))])
            identity_kind = column.get("identity_kind")
            generated_kind = column.get("generated_kind")
            default_value = column.get("default_value")
            if generated_kind == "s" and default_value:
                parts.extend(["GENERATED ALWAYS AS", f"({default_value})", "STORED"])
            elif identity_kind == "a":
                parts.extend(["GENERATED ALWAYS AS IDENTITY"])
            elif identity_kind == "d":
                parts.extend(["GENERATED BY DEFAULT AS IDENTITY"])
            elif default_value:
                parts.extend(["DEFAULT", str(default_value)])
            if not column["is_nullable"]:
                parts.append("NOT NULL")
            definitions.append("    " + " ".join(parts))
        for constraint in constraints:
            definitions.append(
                "    CONSTRAINT "
                + quote_identifier(str(constraint["constraint_name"]))
                + " "
                + str(constraint["definition"])
            )

        persistence = "UNLOGGED " if table["relpersistence"] == "u" else ""
        ddl = (
            f"CREATE {persistence}TABLE {qualified_name(str(table['schema_name']), str(table['object_name']))} (\n"
            + ",\n".join(definitions)
            + "\n)"
        )
        if partition_key:
            ddl += f" PARTITION BY {partition_key}"
        if table.get("tablespace_name"):
            ddl += f" TABLESPACE {quote_identifier(str(table['tablespace_name']))}"
        ddl += ";"
        return self._append_table_comments(ddl, table, columns)

    def _append_table_comments(
        self,
        ddl: str,
        table: Dict[str, Any],
        columns: Sequence[Dict[str, Any]],
    ) -> str:
        if table.get("description"):
            ddl += (
                "\n\nCOMMENT ON TABLE "
                + qualified_name(str(table["schema_name"]), str(table["object_name"]))
                + " IS "
                + quote_literal(str(table["description"]))
                + ";"
            )
        for column in columns:
            if column.get("description"):
                ddl += (
                    "\nCOMMENT ON COLUMN "
                    + qualified_name(str(table["schema_name"]), str(table["object_name"]))
                    + "."
                    + quote_identifier(str(column["column_name"]))
                    + " IS "
                    + quote_literal(str(column["description"]))
                    + ";"
                )
        return ddl

    def extract_views(
        self, schemas: Sequence[str]
    ) -> Tuple[List[DatabaseObject], List[ExtractionIssue]]:
        rows = self._fetch_all(
            """
            SELECT c.oid AS catalog_oid,
                   n.nspname AS schema_name,
                   c.relname AS object_name,
                   c.relkind,
                   pg_catalog.pg_get_viewdef(c.oid, true) AS definition,
                   pg_catalog.obj_description(c.oid, 'pg_class') AS description,
                   pg_catalog.pg_get_userbyid(c.relowner) AS owner_name,
                   c.relispopulated AS is_populated
            FROM pg_catalog.pg_class c
            JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
            WHERE c.relkind IN ('v', 'm')
              AND n.nspname = ANY(%s::text[])
            ORDER BY n.nspname, c.relname
            """,
            (list(schemas),),
        )
        objects: List[DatabaseObject] = []
        for row in rows:
            is_materialized = row["relkind"] == "m"
            prefix = "CREATE MATERIALIZED VIEW" if is_materialized else "CREATE OR REPLACE VIEW"
            ddl = (
                f"{prefix} {qualified_name(str(row['schema_name']), str(row['object_name']))} AS\n"
                f"{str(row['definition']).rstrip(';')};"
            )
            if row.get("description"):
                object_keyword = "MATERIALIZED VIEW" if is_materialized else "VIEW"
                ddl += (
                    f"\n\nCOMMENT ON {object_keyword} "
                    + qualified_name(str(row["schema_name"]), str(row["object_name"]))
                    + " IS "
                    + quote_literal(str(row["description"]))
                    + ";"
                )
            objects.append(
                DatabaseObject(
                    object_type="view",
                    schema_name=str(row["schema_name"]),
                    object_name=str(row["object_name"]),
                    identity=str(row["object_name"]),
                    source_database=self.config.database.source_database,
                    ddl=ddl,
                    description=row["description"],
                    raw={
                        "catalog_class": "pg_class",
                        "catalog_oid": row["catalog_oid"],
                        "view_kind": "materialized" if is_materialized else "regular",
                        "definition": row["definition"],
                        "owner": row["owner_name"],
                        "is_populated": row["is_populated"] if is_materialized else None,
                    },
                )
            )
        return objects, []

    def extract_routines(
        self, schemas: Sequence[str]
    ) -> Tuple[List[DatabaseObject], List[ExtractionIssue]]:
        rows = self._fetch_all(
            """
            SELECT p.oid AS catalog_oid,
                   n.nspname AS schema_name,
                   p.proname AS object_name,
                   p.prokind,
                   pg_catalog.pg_get_function_identity_arguments(p.oid) AS identity_arguments,
                   pg_catalog.pg_get_function_arguments(p.oid) AS arguments,
                   pg_catalog.pg_get_function_result(p.oid) AS return_type,
                   pg_catalog.pg_get_functiondef(p.oid) AS ddl,
                   l.lanname AS language,
                   p.prosrc AS body,
                   p.provolatile AS volatility_code,
                   p.prosecdef AS security_definer,
                   p.proleakproof AS leakproof,
                   p.proparallel AS parallel_code,
                   pg_catalog.obj_description(p.oid, 'pg_proc') AS description,
                   pg_catalog.pg_get_userbyid(p.proowner) AS owner_name
            FROM pg_catalog.pg_proc p
            JOIN pg_catalog.pg_namespace n ON n.oid = p.pronamespace
            JOIN pg_catalog.pg_language l ON l.oid = p.prolang
            WHERE p.prokind IN ('f', 'p')
              AND n.nspname = ANY(%s::text[])
            ORDER BY n.nspname, p.proname,
                     pg_catalog.pg_get_function_identity_arguments(p.oid)
            """,
            (list(schemas),),
        )
        objects: List[DatabaseObject] = []
        for row in rows:
            object_type = "procedure" if row["prokind"] == "p" else "function"
            identity = f"{row['object_name']}({row['identity_arguments']})"
            objects.append(
                DatabaseObject(
                    object_type=object_type,
                    schema_name=str(row["schema_name"]),
                    object_name=str(row["object_name"]),
                    identity=identity,
                    source_database=self.config.database.source_database,
                    ddl=str(row["ddl"]),
                    description=row["description"],
                    raw={
                        "catalog_class": "pg_proc",
                        "catalog_oid": row["catalog_oid"],
                        "identity_arguments": row["identity_arguments"],
                        "arguments": row["arguments"],
                        "return_type": row["return_type"],
                        "language": row["language"],
                        "body": row["body"],
                        "volatility": {
                            "i": "immutable",
                            "s": "stable",
                            "v": "volatile",
                        }.get(row["volatility_code"], row["volatility_code"]),
                        "security_definer": row["security_definer"],
                        "leakproof": row["leakproof"],
                        "parallel_safety": {
                            "s": "safe",
                            "r": "restricted",
                            "u": "unsafe",
                        }.get(row["parallel_code"], row["parallel_code"]),
                        "owner": row["owner_name"],
                    },
                )
            )
        return objects, []

    def extract_indexes(
        self, schemas: Sequence[str]
    ) -> Tuple[List[DatabaseObject], List[ExtractionIssue]]:
        rows = self._fetch_all(
            """
            SELECT idx.oid AS catalog_oid,
                   ns.nspname AS schema_name,
                   idx.relname AS object_name,
                   tns.nspname AS table_schema,
                   tbl.relname AS table_name,
                   tbl.oid AS table_oid,
                   am.amname AS access_method,
                   i.indisunique AS is_unique,
                   i.indisprimary AS is_primary,
                   i.indisvalid AS is_valid,
                   i.indisready AS is_ready,
                   pg_catalog.pg_get_indexdef(idx.oid) AS ddl,
                   pg_catalog.pg_get_expr(i.indpred, i.indrelid, true) AS predicate,
                   ARRAY(
                       SELECT pg_catalog.pg_get_indexdef(idx.oid, pos, true)
                       FROM generate_series(1, i.indnkeyatts) AS pos
                   ) AS index_columns,
                   pg_catalog.obj_description(idx.oid, 'pg_class') AS description
            FROM pg_catalog.pg_index i
            JOIN pg_catalog.pg_class idx ON idx.oid = i.indexrelid
            JOIN pg_catalog.pg_namespace ns ON ns.oid = idx.relnamespace
            JOIN pg_catalog.pg_class tbl ON tbl.oid = i.indrelid
            JOIN pg_catalog.pg_namespace tns ON tns.oid = tbl.relnamespace
            JOIN pg_catalog.pg_am am ON am.oid = idx.relam
            WHERE ns.nspname = ANY(%s::text[])
            ORDER BY ns.nspname, idx.relname
            """,
            (list(schemas),),
        )
        objects = [
            DatabaseObject(
                object_type="index",
                schema_name=str(row["schema_name"]),
                object_name=str(row["object_name"]),
                identity=str(row["object_name"]),
                source_database=self.config.database.source_database,
                ddl=str(row["ddl"]).rstrip(";") + ";",
                description=row["description"],
                raw={
                    "catalog_class": "pg_class",
                    "catalog_oid": row["catalog_oid"],
                    "table_schema": row["table_schema"],
                    "table_name": row["table_name"],
                    "table_oid": row["table_oid"],
                    "index_columns": row["index_columns"],
                    "access_method": row["access_method"],
                    "is_unique": row["is_unique"],
                    "is_primary": row["is_primary"],
                    "is_valid": row["is_valid"],
                    "is_ready": row["is_ready"],
                    "predicate": row["predicate"],
                },
            )
            for row in rows
        ]
        return objects, []

    def extract_sequences(
        self, schemas: Sequence[str]
    ) -> Tuple[List[DatabaseObject], List[ExtractionIssue]]:
        rows = self._fetch_all(
            """
            SELECT c.oid AS catalog_oid,
                   n.nspname AS schema_name,
                   c.relname AS object_name,
                   pg_catalog.format_type(s.seqtypid, NULL) AS data_type,
                   s.seqstart AS start_value,
                   s.seqincrement AS increment_by,
                   s.seqmin AS min_value,
                   s.seqmax AS max_value,
                   s.seqcache AS cache_size,
                   s.seqcycle AS cycle,
                   ps.last_value,
                   tn.nspname AS owned_by_schema,
                   tc.relname AS owned_by_table,
                   ta.attname AS owned_by_column,
                   tc.oid AS owned_by_table_oid,
                   pg_catalog.obj_description(c.oid, 'pg_class') AS description
            FROM pg_catalog.pg_class c
            JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
            JOIN pg_catalog.pg_sequence s ON s.seqrelid = c.oid
            LEFT JOIN pg_catalog.pg_sequences ps
                   ON ps.schemaname = n.nspname AND ps.sequencename = c.relname
            LEFT JOIN pg_catalog.pg_depend dep
                   ON dep.classid = 'pg_class'::regclass
                  AND dep.objid = c.oid
                  AND dep.refclassid = 'pg_class'::regclass
                  AND dep.deptype IN ('a', 'i')
            LEFT JOIN pg_catalog.pg_class tc ON tc.oid = dep.refobjid
            LEFT JOIN pg_catalog.pg_namespace tn ON tn.oid = tc.relnamespace
            LEFT JOIN pg_catalog.pg_attribute ta
                   ON ta.attrelid = dep.refobjid AND ta.attnum = dep.refobjsubid
            WHERE c.relkind = 'S'
              AND n.nspname = ANY(%s::text[])
            ORDER BY n.nspname, c.relname
            """,
            (list(schemas),),
        )
        objects: List[DatabaseObject] = []
        for row in rows:
            ddl = (
                f"CREATE SEQUENCE {qualified_name(str(row['schema_name']), str(row['object_name']))}\n"
                f"    AS {row['data_type']}\n"
                f"    INCREMENT BY {row['increment_by']}\n"
                f"    MINVALUE {row['min_value']}\n"
                f"    MAXVALUE {row['max_value']}\n"
                f"    START WITH {row['start_value']}\n"
                f"    CACHE {row['cache_size']}\n"
                f"    {'CYCLE' if row['cycle'] else 'NO CYCLE'};"
            )
            if row.get("owned_by_table") and row.get("owned_by_column"):
                ddl += (
                    f"\nALTER SEQUENCE {qualified_name(str(row['schema_name']), str(row['object_name']))} "
                    "OWNED BY "
                    + qualified_name(
                        str(row["owned_by_schema"]), str(row["owned_by_table"])
                    )
                    + "."
                    + quote_identifier(str(row["owned_by_column"]))
                    + ";"
                )
            objects.append(
                DatabaseObject(
                    object_type="sequence",
                    schema_name=str(row["schema_name"]),
                    object_name=str(row["object_name"]),
                    identity=str(row["object_name"]),
                    source_database=self.config.database.source_database,
                    ddl=ddl,
                    description=row["description"],
                    raw={
                        "catalog_class": "pg_class",
                        "catalog_oid": row["catalog_oid"],
                        "data_type": row["data_type"],
                        "start_value": row["start_value"],
                        "increment": row["increment_by"],
                        "min_value": row["min_value"],
                        "max_value": row["max_value"],
                        "cache_size": row["cache_size"],
                        "cycle": row["cycle"],
                        "current_value": row["last_value"],
                        "owned_by_schema": row["owned_by_schema"],
                        "owned_by_table": row["owned_by_table"],
                        "owned_by_column": row["owned_by_column"],
                        "owned_by_table_oid": row["owned_by_table_oid"],
                    },
                )
            )
        return objects, []

    def extract_dependencies(
        self, objects: Sequence[DatabaseObject]
    ) -> Tuple[List[DependencyEdge], List[ExtractionIssue]]:
        by_catalog_key = {
            (str(obj.raw.get("catalog_class")), int(obj.raw["catalog_oid"])): obj
            for obj in objects
            if obj.raw.get("catalog_class") and obj.raw.get("catalog_oid") is not None
        }
        rows = self._fetch_all(
            """
            WITH dependency_rows AS (
                SELECT 'pg_class'::text AS source_class,
                       view_class.oid AS source_oid,
                       'pg_class'::text AS target_class,
                       dep.refobjid AS target_oid,
                       'view_reads_from'::text AS relationship
                FROM pg_catalog.pg_rewrite rewrite
                JOIN pg_catalog.pg_class view_class ON view_class.oid = rewrite.ev_class
                JOIN pg_catalog.pg_namespace view_ns ON view_ns.oid = view_class.relnamespace
                JOIN pg_catalog.pg_depend dep
                  ON dep.classid = 'pg_rewrite'::regclass
                 AND dep.objid = rewrite.oid
                 AND dep.refclassid = 'pg_class'::regclass
                WHERE view_class.relkind IN ('v', 'm')
                  AND view_ns.nspname = ANY(%s::text[])
                  AND dep.refobjid <> view_class.oid

                UNION ALL

                SELECT 'pg_proc'::text AS source_class,
                       proc.oid AS source_oid,
                       CASE dep.refclassid
                           WHEN 'pg_class'::regclass THEN 'pg_class'::text
                           WHEN 'pg_proc'::regclass THEN 'pg_proc'::text
                       END AS target_class,
                       dep.refobjid AS target_oid,
                       'routine_depends_on'::text AS relationship
                FROM pg_catalog.pg_proc proc
                JOIN pg_catalog.pg_namespace proc_ns ON proc_ns.oid = proc.pronamespace
                JOIN pg_catalog.pg_depend dep
                  ON dep.classid = 'pg_proc'::regclass
                 AND dep.objid = proc.oid
                 AND dep.refclassid IN ('pg_class'::regclass, 'pg_proc'::regclass)
                WHERE proc.prokind IN ('f', 'p')
                  AND proc_ns.nspname = ANY(%s::text[])
                  AND dep.deptype IN ('n', 'a', 'i')
            )
            SELECT DISTINCT source_class, source_oid, target_class, target_oid, relationship
            FROM dependency_rows
            WHERE target_class IS NOT NULL
            ORDER BY source_class, source_oid, target_class, target_oid
            """,
            (
                sorted({obj.schema_name for obj in objects}),
                sorted({obj.schema_name for obj in objects}),
            ),
        )
        edges: List[DependencyEdge] = []
        for row in rows:
            source = by_catalog_key.get((row["source_class"], row["source_oid"]))
            target = by_catalog_key.get((row["target_class"], row["target_oid"]))
            if source and target and source.object_id != target.object_id:
                edges.append(
                    DependencyEdge(
                        source_id=source.object_id,
                        target_id=target.object_id,
                        relationship=str(row["relationship"]),
                        discovered_via="postgres_catalog",
                    )
                )

        by_relation_oid = {
            int(obj.raw["catalog_oid"]): obj
            for obj in objects
            if obj.raw.get("catalog_class") == "pg_class"
            and obj.raw.get("catalog_oid") is not None
        }
        for obj in objects:
            if obj.object_type == "index" and obj.raw.get("table_oid"):
                target = by_relation_oid.get(int(obj.raw["table_oid"]))
                if target:
                    edges.append(
                        DependencyEdge(
                            source_id=obj.object_id,
                            target_id=target.object_id,
                            relationship="indexes",
                            discovered_via="pg_index",
                        )
                    )
            if obj.object_type == "sequence" and obj.raw.get("owned_by_table_oid"):
                target = by_relation_oid.get(int(obj.raw["owned_by_table_oid"]))
                if target:
                    edges.append(
                        DependencyEdge(
                            source_id=obj.object_id,
                            target_id=target.object_id,
                            relationship="owned_by",
                            discovered_via="pg_depend",
                            details={"column": obj.raw.get("owned_by_column")},
                        )
                    )
            if obj.object_type == "table":
                for foreign_key in obj.raw.get("foreign_keys", []):
                    target = next(
                        (
                            candidate
                            for candidate in objects
                            if candidate.object_type == "table"
                            and candidate.schema_name == foreign_key.get("referenced_schema")
                            and candidate.object_name == foreign_key.get("referenced_table")
                        ),
                        None,
                    )
                    if target:
                        edges.append(
                            DependencyEdge(
                                source_id=obj.object_id,
                                target_id=target.object_id,
                                relationship="foreign_key_to",
                                discovered_via="pg_constraint",
                                details={
                                    "constraint": foreign_key.get("constraint_name"),
                                    "columns": foreign_key.get("columns", []),
                                    "referenced_columns": foreign_key.get(
                                        "referenced_columns", []
                                    ),
                                },
                            )
                        )

        unique: Dict[Tuple[str, str, str], DependencyEdge] = {}
        for edge in edges:
            unique[(edge.source_id, edge.target_id, edge.relationship)] = edge
        return list(unique.values()), []
