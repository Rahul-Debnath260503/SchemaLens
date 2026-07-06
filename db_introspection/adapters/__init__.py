from db_introspection.adapters.base import DatabaseAdapter
from db_introspection.adapters.postgresql import PostgreSQLAdapter
from db_introspection.config import AppConfig
from db_introspection.errors import UnsupportedDatabaseError


def create_adapter(config: AppConfig) -> DatabaseAdapter:
    engine = config.database.engine
    if engine in {"postgresql", "postgres", "pgsql"}:
        return PostgreSQLAdapter(config)
    raise UnsupportedDatabaseError(
        f"No adapter is installed for database engine '{engine}'"
    )


__all__ = ["DatabaseAdapter", "PostgreSQLAdapter", "create_adapter"]

