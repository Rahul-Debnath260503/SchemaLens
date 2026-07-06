from dataclasses import replace
from pathlib import Path

from db_introspection.config import load_config
from db_introspection.enrichment import enrich_objects
from db_introspection.models import DatabaseObject, ExtractionBundle
from db_introspection.validation import validate_output
from db_introspection.writers import ArtifactWriter


def config_for(tmp_path: Path):
    path = tmp_path / "configuration.ini"
    path.write_text(
        """
[DATABASE]
host = localhost
port = 5432
dbname = app
user = reader

[OUTPUT]
base_dir = generated
""",
        encoding="utf-8",
    )
    return load_config(path)


def test_writer_creates_complete_and_valid_artifact_set(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    table = DatabaseObject(
        object_type="table",
        schema_name="public",
        object_name="rainfall",
        identity="rainfall",
        source_database=config.database.source_database,
        ddl='CREATE TABLE "public"."rainfall" ("amount" numeric);',
        raw={
            "columns": [
                {
                    "ordinal_position": 1,
                    "column_name": "amount",
                    "data_type": "numeric",
                    "is_nullable": True,
                    "default_value": None,
                    "description": None,
                }
            ],
            "constraints": [],
            "sample_row": {"amount": "12.5"},
            "sample_row_captured": True,
            "sample_values_included": True,
        },
    )
    enrich_objects([table], [])
    bundle = ExtractionBundle(
        source_database=config.database.source_database,
        source_metadata={"server_version_num": 160000},
        objects=[table],
    )

    writer = ArtifactWriter(config)
    writer.write_bundle(bundle)
    writer.write_run_summary({"status": "success"})
    result = validate_output(config.output_dir)

    assert result["valid"] is True
    assert result["object_count"] == 1
    assert (config.output_dir / "tables" / "public.rainfall.json").is_file()
    assert (config.output_dir / "tables" / "public.rainfall.sql").is_file()
    assert (config.output_dir / "tables" / "public.rainfall.md").is_file()
    assert (config.output_dir / "samples" / "public.rainfall.sample.json").is_file()


def test_writer_prunes_stale_generated_objects(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    stale = config.output_dir / "tables" / "old.table.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}", encoding="utf-8")
    bundle = ExtractionBundle(
        source_database=config.database.source_database,
        source_metadata={},
    )

    ArtifactWriter(config).write_bundle(bundle)

    assert not stale.exists()
