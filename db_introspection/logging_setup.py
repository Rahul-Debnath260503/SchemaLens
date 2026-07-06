from __future__ import annotations

import logging
from pathlib import Path

from db_introspection.config import LoggingSettings


def configure_logging(settings: LoggingSettings, output_dir: Path) -> Path:
    log_path = settings.log_file
    if not log_path.is_absolute():
        log_path = output_dir / log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)

    level = getattr(logging, settings.level, logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    if settings.console_output:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root.addHandler(console_handler)
    return log_path

