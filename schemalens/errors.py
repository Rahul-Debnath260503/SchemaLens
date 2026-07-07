class SchemaLensError(Exception):
    """Base exception for controlled SchemaLens failures."""


class SettingsError(SchemaLensError):
    """Raised when environment configuration is invalid."""


class KnowledgeBaseError(SchemaLensError):
    """Raised when catalog or vector index data is unavailable or inconsistent."""


class ProviderError(SchemaLensError):
    """Raised when an external model or embedding provider fails."""

