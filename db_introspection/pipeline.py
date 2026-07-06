from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Callable, List, Sequence, Tuple

from db_introspection.adapters import create_adapter
from db_introspection.config import AppConfig
from db_introspection.enrichment import enrich_objects, infer_textual_dependencies
from db_introspection.models import (
    DatabaseObject,
    ExtractionBundle,
    ExtractionIssue,
    utc_timestamp,
)
from db_introspection.validation import validate_bundle, validate_output
from db_introspection.writers import ArtifactWriter


LOGGER = logging.getLogger(__name__)


class ExtractionPipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.writer = ArtifactWriter(config)

    def run(self) -> dict:
        started_at = utc_timestamp()
        started_clock = time.perf_counter()
        bundle = ExtractionBundle(
            source_database=self.config.database.source_database,
            source_metadata={},
        )
        schemas: List[str] = []

        with create_adapter(self.config) as adapter:
            bundle.source_metadata = adapter.server_metadata()
            schemas = adapter.discover_schemas()
            if not schemas:
                bundle.issues.append(
                    ExtractionIssue(
                        severity="error",
                        stage="schema_discovery",
                        message="No schemas matched the configured introspection scope",
                    )
                )
            LOGGER.info("Discovered %s schemas: %s", len(schemas), ", ".join(schemas))

            collectors: List[
                Tuple[
                    str,
                    Callable[
                        [Sequence[str]],
                        Tuple[List[DatabaseObject], List[ExtractionIssue]],
                    ],
                ]
            ] = [
                ("tables", adapter.extract_tables),
                ("views", adapter.extract_views),
                ("routines", adapter.extract_routines),
            ]
            if self.config.introspection.include_indexes:
                collectors.append(("indexes", adapter.extract_indexes))
            if self.config.introspection.include_sequences:
                collectors.append(("sequences", adapter.extract_sequences))

            for stage, collector in collectors:
                stage_start = time.perf_counter()
                try:
                    objects, issues = collector(schemas)
                    bundle.objects.extend(objects)
                    bundle.issues.extend(issues)
                    LOGGER.info(
                        "Stage %s extracted %s objects in %.2fs",
                        stage,
                        len(objects),
                        time.perf_counter() - stage_start,
                    )
                except Exception as exc:
                    LOGGER.exception("Stage %s failed", stage)
                    bundle.issues.append(
                        ExtractionIssue(
                            severity="error",
                            stage=stage,
                            message=f"Extraction stage failed: {exc}",
                            exception_type=exc.__class__.__name__,
                        )
                    )

            if self.config.introspection.include_dependencies:
                try:
                    edges, issues = adapter.extract_dependencies(bundle.objects)
                    bundle.issues.extend(issues)
                    for edge in edges:
                        bundle.add_edge(edge)
                except Exception as exc:
                    LOGGER.exception("Dependency extraction failed")
                    bundle.issues.append(
                        ExtractionIssue(
                            severity="error",
                            stage="dependencies",
                            message=f"Dependency extraction failed: {exc}",
                            exception_type=exc.__class__.__name__,
                        )
                    )

        if self.config.introspection.include_dependencies:
            for edge in infer_textual_dependencies(bundle.objects, bundle.edges):
                bundle.add_edge(edge)
        enrich_objects(bundle.objects, bundle.edges)

        for warning in validate_bundle(bundle.objects, bundle.edges):
            bundle.issues.append(
                ExtractionIssue(
                    severity="warning",
                    stage="validation",
                    message=warning,
                )
            )

        self.writer.write_bundle(bundle)
        artifact_validation = validate_output(
            self.config.output_dir,
            self.config.chatbot.catalog_filename,
        )

        counts = Counter(obj.object_type for obj in bundle.objects)
        issue_counts = Counter(issue.severity for issue in bundle.issues)
        status = "success"
        if issue_counts.get("error"):
            status = "partial_success" if bundle.objects else "failed"
        elif issue_counts.get("warning"):
            status = "success_with_warnings"
        summary = {
            "schema_version": "1.0",
            "status": status,
            "source_database": bundle.source_database,
            "profile": self.config.database.profile,
            "started_at": started_at,
            "completed_at": utc_timestamp(),
            "duration_seconds": round(time.perf_counter() - started_clock, 3),
            "schemas_scanned": schemas,
            "schema_count": len(schemas),
            "object_count": len(bundle.objects),
            "counts_by_type": dict(sorted(counts.items())),
            "dependency_edge_count": len(bundle.edges),
            "issue_counts": dict(sorted(issue_counts.items())),
            "issues": [issue.to_dict() for issue in bundle.issues],
            "artifact_validation": artifact_validation,
            "output_directory": str(self.config.output_dir),
        }
        self.writer.write_run_summary(summary)
        LOGGER.info(
            "Extraction completed status=%s objects=%s edges=%s duration=%.2fs",
            status,
            len(bundle.objects),
            len(bundle.edges),
            summary["duration_seconds"],
        )
        return summary

