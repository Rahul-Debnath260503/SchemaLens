class IntrospectionError(Exception):
    """Base exception for controlled extraction failures."""


class ConfigurationError(IntrospectionError):
    """Raised when runtime configuration is invalid."""


class ConnectionError(IntrospectionError):
    """Raised when the database cannot be reached safely."""


class UnsupportedDatabaseError(IntrospectionError):
    """Raised when no adapter exists for the configured engine."""


class ValidationError(IntrospectionError):
    """Raised when generated artifacts fail consistency checks."""

