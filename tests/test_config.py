from pathlib import Path

import pytest

from db_introspection.config import load_config
from db_introspection.errors import ConfigurationError


def write_config(path: Path, extra: str = "") -> None:
    path.write_text(
        """
[DATABASE]
host = localhost
port = 5432
dbname = app
user = reader
password = file-secret
"""
        + extra,
        encoding="utf-8",
    )


def test_minimal_config_uses_production_defaults(tmp_path: Path) -> None:
    path = tmp_path / "configuration.ini"
    write_config(path)

    config = load_config(path)

    assert config.database.engine == "postgresql"
    assert config.database.sslmode == "prefer"
    assert config.introspection.sample_row_limit == 1
    assert config.introspection.include_dependencies is True
    assert config.output_dir == tmp_path / "output"


def test_named_profile_and_environment_password(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "configuration.ini"
    write_config(
        path,
        """

[DATABASE:analytics]
host = analytics-db
port = 5433
dbname = warehouse
user = metadata
password = stale

[OUTPUT]
namespace_by_profile = true
""",
    )
    monkeypatch.setenv("DB_TO_DEFINITION_ANALYTICS_PASSWORD", "injected")

    config = load_config(path, "analytics")

    assert config.database.password == "injected"
    assert config.database.profile == "analytics"
    assert config.output_dir == tmp_path / "output" / "analytics"


def test_invalid_sample_limit_fails_fast(tmp_path: Path) -> None:
    path = tmp_path / "configuration.ini"
    write_config(path, "\n[INTROSPECTION]\nsample_row_limit = 25\n")

    with pytest.raises(ConfigurationError, match="must be 0 or 1"):
        load_config(path)

