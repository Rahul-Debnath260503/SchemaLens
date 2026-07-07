from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

from schemalens.config import load_settings
from schemalens.errors import SchemaLensError
from schemalens.evaluation import (
    EVALUATION_JUDGE_DEFAULT_MODELS,
    SchemaLensEvaluator,
)
from schemalens.indexing import IndexingService
from schemalens.knowledge import KnowledgeCatalog
from schemalens.vectorstores import create_vector_store


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="schemalens",
        description="SchemaLens database knowledge indexing and chat application.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Environment file path (default: .env).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("index", help="Build the configured vector index.")
    subparsers.add_parser("check", help="Check catalog, keys, and index readiness.")
    evaluate = subparsers.add_parser(
        "evaluate", help="Run the advanced database-chatbot evaluation suite."
    )
    evaluate.add_argument(
        "--questions",
        type=Path,
        default=Path("evaluation/advanced_questions.json"),
        help="Evaluation question JSON file.",
    )
    evaluate.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation/results"),
        help="Checkpoint and report directory.",
    )
    evaluate.add_argument("--limit", type=int, help="Run only the first N questions.")
    evaluate.add_argument(
        "--resume", action="store_true", help="Reuse completed checkpoint results."
    )
    evaluate.add_argument(
        "--no-judge",
        action="store_true",
        help="Run deterministic checks without the LLM judge pass.",
    )
    evaluate.add_argument(
        "--request-delay",
        type=float,
        default=2.0,
        help="Seconds to wait between answer and judge requests (default: 2).",
    )
    evaluate.add_argument(
        "--judge-provider",
        choices=sorted(EVALUATION_JUDGE_DEFAULT_MODELS),
        help="Optional independent LLM provider used to score answers.",
    )
    evaluate.add_argument(
        "--judge-model",
        help="Judge model override; defaults to the provider's recommended model.",
    )
    evaluate.add_argument(
        "--max-context-chars",
        type=int,
        help="Evaluation-only context budget override.",
    )
    evaluate.add_argument(
        "--max-output-tokens",
        type=int,
        help="Evaluation-only answer token budget override.",
    )
    serve = subparsers.add_parser("serve", help="Start the SchemaLens web application.")
    serve.add_argument("--reload", action="store_true", help="Enable development reload.")
    return parser


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        settings = load_settings(args.env_file)
        _configure_logging(settings.log_level)
        if args.command == "index":
            result = IndexingService(settings).build()
            print(result.model_dump_json(indent=2))
            return 0
        if args.command == "check":
            catalog = KnowledgeCatalog(settings.catalog_paths).load()
            store = create_vector_store(settings)
            manifest = store.manifest()
            result = {
                "application": settings.app_name,
                "provider": settings.model_provider,
                "model": settings.model_name,
                "provider_configured": settings.provider_ready,
                "embeddings_configured": settings.embeddings_ready,
                "vector_backend": settings.vector_backend,
                "index_ready": bool(manifest),
                "index_current": bool(
                    manifest
                    and manifest.get("catalog_fingerprint") == catalog.fingerprint
                    and manifest.get("embedding_model")
                    == settings.huggingface_embedding_model
                ),
                "index_manifest": manifest,
                **catalog.stats(),
            }
            print(json.dumps(result, indent=2, default=str))
            return 0 if result["index_current"] else 1
        if args.command == "evaluate":
            evaluator = SchemaLensEvaluator(
                settings,
                args.questions.resolve(),
                args.output_dir.resolve(),
                judge_answers=not args.no_judge,
                request_delay_seconds=args.request_delay,
                judge_provider_name=args.judge_provider,
                judge_model=args.judge_model,
                max_context_chars=args.max_context_chars,
                max_output_tokens=args.max_output_tokens,
            )
            result = asyncio.run(
                evaluator.run(limit=args.limit, resume=args.resume)
            )
            print(json.dumps(result["summary"], indent=2, default=str))
            return 0 if result["summary"]["error_count"] == 0 else 2

        import uvicorn

        uvicorn.run(
            "schemalens.api:app",
            host=settings.host,
            port=settings.port,
            reload=args.reload,
            factory=False,
        )
        return 0
    except SchemaLensError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
