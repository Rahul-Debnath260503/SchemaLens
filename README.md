# DB to Definition
.\.venv\Scripts\python.exe -m schemalens serve
This project contains two production-oriented layers:

- `db_introspection` is a read-only PostgreSQL introspection pipeline that
  exports normalized JSON, recreation-oriented SQL, Markdown, and lineage.
- `SchemaLens` is an evidence-grounded RAG application that indexes those
  exports and answers database questions through a responsive web interface.

See [SCHEMALENS.md](SCHEMALENS.md) for chatbot configuration and operation.

## What Is Extracted

- Schemas selected by configuration
- Tables, ordered columns, native types, defaults, nullability, and comments
- Primary keys, foreign keys, unique constraints, and check constraints
- One deterministic sample row per table when enabled and permitted
- Regular and materialized views with definitions
- Overload-safe functions and procedures with arguments, return types, bodies,
  language, volatility, and complete `pg_get_functiondef` output
- Index definitions, expressions, methods, and parent tables
- Sequence settings, current values when visible, and ownership
- Catalog dependencies plus clearly labeled textual-reference inferences

The extractor never calls a database function or procedure and opens its
PostgreSQL session in read-only mode.

## Project Structure

```text
db_to_definition/
|-- configuration.ini              # Local credentials; ignored by Git
|-- configuration.example.ini      # Safe configuration template
|-- methodology.md                 # Architecture and delivery methodology
|-- pyproject.toml
|-- requirements.txt
|-- db_introspection/
|   |-- adapters/
|   |   |-- base.py                 # Cross-database adapter contract
|   |   `-- postgresql.py           # PostgreSQL catalog implementation
|   |-- writers/
|   |   `-- artifacts.py            # JSON, SQL, Markdown, and manifests
|   |-- cli.py
|   |-- config.py
|   |-- enrichment.py
|   |-- models.py
|   |-- pipeline.py
|   `-- validation.py
|-- tests/
`-- output/                         # Generated and ignored by Git
```

## 1. Prepare Python

Python 3.9 or later is supported.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

The installed package can optionally expose the `db-to-definition` command:

```powershell
python -m pip install -e .
```

All examples below also work without installing the package by using
`python -m db_introspection` from the project root.

SchemaLens commands use `python -m schemalens` or the installed `schemalens`
console command.

## 2. Configure the Database

The existing `[DATABASE]` section remains valid. Settings omitted from it use
safe defaults documented in `configuration.example.ini`.

For production, leave `password` empty in the file and inject it for the
process:

```powershell
$env:DB_TO_DEFINITION_PASSWORD = "your-secret"
```

Useful controls include:

- `schemas`: comma-separated allowlist; empty means all non-system schemas.
- `sample_row_limit`: `1` captures the requested first row; `0` disables it.
- `include_sensitive_samples`: when false, the row is queried to verify access
  but values are not written to disk.
- `namespace_by_profile`: place outputs under `output/<profile>/` when several
  databases share this project.
- `sslmode`: use `verify-full` with a trusted certificate for production.

## 3. Verify Connectivity

```powershell
python -m db_introspection --config configuration.ini check-connection
```

This checks the read-only session, server metadata, and visible schemas without
writing extracted definitions.

## 4. Run the Extraction

```powershell
python -m db_introspection --config configuration.ini extract --strict
```

Optional one-run overrides:

```powershell
python -m db_introspection --config configuration.ini extract --schemas public,dss
python -m db_introspection --config configuration.ini extract --no-samples
```

`--strict` returns a non-zero exit code if any extraction stage records an
error. Without it, a useful partial extraction can complete and describe its
problems in `run-summary.json`.

## 5. Review the Output

```text
output/
|-- manifests/
|   |-- catalog.json
|   |-- dependency-graph.json
|   `-- run-summary.json
|-- tables/                         # .json, .sql, and .md per table
|-- views/
|-- functions/
|-- procedures/
|-- indexes/
|-- sequences/
|-- samples/                        # One JSON sample artifact per table
|-- docs/database-overview.md
`-- logs/extraction.log
```

Start with `manifests/run-summary.json`. A successful run reports object counts,
issues, elapsed time, scanned schemas, dependency-edge count, and artifact
validation. Then inspect representative table, routine, and view files.

Validate an existing result independently with:

```powershell
python -m db_introspection --config configuration.ini validate
```

## Multiple Databases

Add another profile without changing code:

```ini
[DATABASE:analytics]
engine = postgresql
host = analytics.example.internal
port = 5432
dbname = analytics
user = metadata_reader
password =
sslmode = verify-full
```

Set `namespace_by_profile = true` in `[OUTPUT]`, then run:

```powershell
$env:DB_TO_DEFINITION_ANALYTICS_PASSWORD = "your-secret"
python -m db_introspection --config configuration.ini --profile analytics extract --strict
```

For SchemaLens, point the chatbot at every profile output with a glob:

```dotenv
SCHEMALENS_CATALOG_PATHS=output/*/manifests/catalog.json
```

Then rebuild the knowledge index and start the application:

```powershell
python -m schemalens index
python -m schemalens serve
```

The SchemaLens UI will show `All Databases` plus each indexed database. Choosing
a database filters retrieval before evidence is sent to the LLM, which keeps
answers database-specific and avoids spending tokens on unrelated schemas.

Each adapter must produce the same `DatabaseObject` and `DependencyEdge`
contracts. Consequently, future chatbot ingestion can treat PostgreSQL and any
later database engines identically.

## Security Notes

- Use a metadata account with `CONNECT`, catalog visibility, and `SELECT` only
  where samples are authorized.
- Keep `configuration.ini` and `output/` out of source control.
- Treat DDL, routine bodies, logs, and samples as sensitive data.
- Prefer environment-injected passwords and TLS certificate verification.
- Review inferred dependency edges: `postgres_catalog` edges are authoritative;
  `definition_text` edges are heuristic and include a confidence value.

## Tests

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m pytest
```

The unit suite does not connect to a live database. A real `check-connection`
and extraction run provide the integration verification for the configured
PostgreSQL version and permissions.
