from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence

from db_introspection.adapters import create_adapter
from db_introspection.config import AppConfig, load_config
from db_introspection.errors import IntrospectionError
from db_introspection.logging_setup import configure_logging
from db_introspection.pipeline import ExtractionPipeline
from db_introspection.validation import validate_output
from db_introspection.writers import ArtifactWriter


LOGGER = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="db-to-definition",
        description="Extract database definitions into JSON, SQL, and Markdown artifacts.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configuration.ini"),
        help="Path to the INI configuration file (default: configuration.ini).",
    )
    parser.add_argument(
        "--profile",
        default="DATABASE",
        help="DATABASE for the default section, or the suffix from [DATABASE:name].",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract", help="Run full metadata extraction.")
    extract.add_argument(
        "--schemas",
        help="Comma-separated schema override for this run.",
    )
    extract.add_argument(
        "--no-samples",
        action="store_true",
        help="Disable first-row sample collection for this run.",
    )
    extract.add_argument(
        "--strict",
        action="store_true",
        help="Return a non-zero exit code when any extraction error is recorded.",
    )

    subparsers.add_parser(
        "check-connection", help="Verify read-only connectivity and catalog access."
    )
    subparsers.add_parser(
        "validate", help="Validate an existing output catalog and dependency graph."
    )
    return parser


def _load_runtime_config(args: argparse.Namespace) -> AppConfig:
    config = load_config(args.config, args.profile)
    if getattr(args, "schemas", None):
        schemas = [item.strip() for item in args.schemas.split(",") if item.strip()]
        config = replace(
            config,
            introspection=replace(config.introspection, schemas=schemas),
        )
    if getattr(args, "no_samples", False):
        config = replace(
            config,
            introspection=replace(config.introspection, sample_row_limit=0),
        )
    return config


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config = _load_runtime_config(args)
        ArtifactWriter(config).prepare()
        configure_logging(config.logging, config.output_dir)

        if args.command == "check-connection":
            with create_adapter(config) as adapter:
                metadata = adapter.server_metadata()
                schemas = adapter.discover_schemas()
            result = {
                "status": "success",
                "source_database": config.database.source_database,
                "server": metadata,
                "schemas": schemas,
            }
            print(json.dumps(result, indent=2, default=str))
            return 0

        if args.command == "validate":
            result = validate_output(
                config.output_dir,
                config.chatbot.catalog_filename,
            )
            print(json.dumps(result, indent=2, default=str))
            return 0

        summary = ExtractionPipeline(config).run()
        print(json.dumps(summary, indent=2, default=str))
        if args.strict and summary["issue_counts"].get("error", 0):
            return 2
        return 0 if summary["status"] != "failed" else 2
    except (IntrospectionError, FileExistsError) as exc:
        LOGGER.error("%s", exc)
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Extraction interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        LOGGER.exception("Unexpected extraction failure")
        print(
            f"error: unexpected {exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
