from __future__ import annotations

import configparser
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from db_introspection.errors import ConfigurationError


SYSTEM_SCHEMAS = (
    "pg_catalog",
    "information_schema",
    "pg_toast",
)


def _as_bool(parser: configparser.ConfigParser, section: str, key: str, default: bool) -> bool:
    try:
        return parser.getboolean(section, key, fallback=default)
    except ValueError as exc:
        raise ConfigurationError(f"{section}.{key} must be true or false") from exc


def _as_int(parser: configparser.ConfigParser, section: str, key: str, default: int) -> int:
    try:
        return parser.getint(section, key, fallback=default)
    except ValueError as exc:
        raise ConfigurationError(f"{section}.{key} must be an integer") from exc


def _split_csv(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class DatabaseSettings:
    profile: str
    engine: str
    host: str
    port: int
    dbname: str
    user: str
    password: str
    sslmode: str
    connect_timeout: int
    statement_timeout_ms: int
    application_name: str

    @property
    def source_database(self) -> str:
        return f"{self.engine}:{self.profile}:{self.dbname}"


@dataclass(frozen=True)
class OutputSettings:
    base_dir: Path
    write_json: bool
    write_sql: bool
    write_markdown: bool
    overwrite_existing: bool
    include_sensitive_samples: bool
    namespace_by_profile: bool


@dataclass(frozen=True)
class IntrospectionSettings:
    schemas: List[str]
    include_system_schemas: bool
    include_indexes: bool
    include_sequences: bool
    include_dependencies: bool
    sample_row_limit: int


@dataclass(frozen=True)
class LoggingSettings:
    level: str
    log_file: Path
    console_output: bool


@dataclass(frozen=True)
class ChatbotSettings:
    catalog_filename: str
    embedding_ready: bool
    chunk_size_target: int
    max_tokens_hint: int


@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    database: DatabaseSettings
    output: OutputSettings
    introspection: IntrospectionSettings
    logging: LoggingSettings
    chatbot: ChatbotSettings

    @property
    def output_dir(self) -> Path:
        root = self.output.base_dir
        if self.output.namespace_by_profile:
            return root / self.database.profile
        return root


def _environment_value(profile: str, key: str, fallback: str) -> str:
    normalized_profile = re.sub(r"[^A-Z0-9]", "_", profile.upper())
    profile_key = f"DB_TO_DEFINITION_{normalized_profile}_{key.upper()}"
    shared_key = f"DB_TO_DEFINITION_{key.upper()}"
    return os.getenv(profile_key, os.getenv(shared_key, fallback))


def load_config(path: Path, profile: str = "DATABASE") -> AppConfig:
    config_path = path.expanduser().resolve()
    if not config_path.is_file():
        raise ConfigurationError(f"Configuration file not found: {config_path}")

    parser = configparser.ConfigParser(interpolation=None)
    try:
        with config_path.open("r", encoding="utf-8-sig") as handle:
            parser.read_file(handle)
    except (OSError, configparser.Error) as exc:
        raise ConfigurationError(f"Cannot read configuration: {exc}") from exc

    section = profile if profile.upper() == "DATABASE" else f"DATABASE:{profile}"
    if not parser.has_section(section):
        raise ConfigurationError(f"Database profile [{section}] was not found")

    required = ("host", "port", "dbname", "user")
    missing = [key for key in required if not parser.get(section, key, fallback="").strip()]
    if missing:
        raise ConfigurationError(
            f"Missing required values in [{section}]: {', '.join(missing)}"
        )

    profile_name = "default" if section == "DATABASE" else profile
    password = _environment_value(
        profile_name,
        "password",
        parser.get(section, "password", fallback=""),
    )
    try:
        port = int(parser.get(section, "port"))
    except ValueError as exc:
        raise ConfigurationError(f"{section}.port must be an integer") from exc
    if not 1 <= port <= 65535:
        raise ConfigurationError(f"{section}.port must be between 1 and 65535")

    project_root = config_path.parent
    output_section = "OUTPUT"
    introspection_section = "INTROSPECTION"
    logging_section = "LOGGING"
    chatbot_section = "CHATBOT"

    base_dir_value = parser.get(output_section, "base_dir", fallback="output")
    base_dir = Path(base_dir_value)
    if not base_dir.is_absolute():
        base_dir = project_root / base_dir

    log_file_value = parser.get(
        logging_section, "log_file", fallback="logs/extraction.log"
    )
    log_file = Path(log_file_value)

    sample_row_limit = _as_int(
        parser, introspection_section, "sample_row_limit", 1
    )
    if sample_row_limit not in (0, 1):
        raise ConfigurationError("INTROSPECTION.sample_row_limit must be 0 or 1")

    config = AppConfig(
        project_root=project_root,
        database=DatabaseSettings(
            profile=profile_name,
            engine=parser.get(section, "engine", fallback="postgresql").strip().lower(),
            host=parser.get(section, "host").strip(),
            port=port,
            dbname=parser.get(section, "dbname").strip(),
            user=parser.get(section, "user").strip(),
            password=password,
            sslmode=parser.get(section, "sslmode", fallback="prefer").strip(),
            connect_timeout=_as_int(parser, section, "connect_timeout", 10),
            statement_timeout_ms=_as_int(
                parser, section, "statement_timeout_ms", 120000
            ),
            application_name=parser.get(
                section, "application_name", fallback="db_to_definition"
            ).strip(),
        ),
        output=OutputSettings(
            base_dir=base_dir.resolve(),
            write_json=_as_bool(parser, output_section, "write_json", True),
            write_sql=_as_bool(parser, output_section, "write_sql", True),
            write_markdown=_as_bool(
                parser, output_section, "write_markdown", True
            ),
            overwrite_existing=_as_bool(
                parser, output_section, "overwrite_existing", True
            ),
            include_sensitive_samples=_as_bool(
                parser, output_section, "include_sensitive_samples", True
            ),
            namespace_by_profile=_as_bool(
                parser, output_section, "namespace_by_profile", False
            ),
        ),
        introspection=IntrospectionSettings(
            schemas=_split_csv(
                parser.get(introspection_section, "schemas", fallback="")
            ),
            include_system_schemas=_as_bool(
                parser, introspection_section, "include_system_schemas", False
            ),
            include_indexes=_as_bool(
                parser, introspection_section, "include_indexes", True
            ),
            include_sequences=_as_bool(
                parser, introspection_section, "include_sequences", True
            ),
            include_dependencies=_as_bool(
                parser, introspection_section, "include_dependencies", True
            ),
            sample_row_limit=sample_row_limit,
        ),
        logging=LoggingSettings(
            level=parser.get(logging_section, "level", fallback="INFO").upper(),
            log_file=log_file,
            console_output=_as_bool(
                parser, logging_section, "console_output", True
            ),
        ),
        chatbot=ChatbotSettings(
            catalog_filename=parser.get(
                chatbot_section, "catalog_filename", fallback="catalog.json"
            ),
            embedding_ready=_as_bool(
                parser, chatbot_section, "embedding_ready", True
            ),
            chunk_size_target=_as_int(
                parser, chatbot_section, "chunk_size_target", 1200
            ),
            max_tokens_hint=_as_int(
                parser, chatbot_section, "max_tokens_hint", 1600
            ),
        ),
    )
    if config.database.engine not in {"postgresql", "postgres", "pgsql"}:
        # The adapter factory gives the final error; this catches likely typos early.
        if not config.database.engine:
            raise ConfigurationError(f"{section}.engine cannot be empty")
    return config

