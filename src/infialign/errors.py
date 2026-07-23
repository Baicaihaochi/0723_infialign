class InfiAlignError(Exception):
    """Base exception for expected pipeline failures."""


class ConfigurationError(InfiAlignError):
    """Raised when a configuration is incomplete or inconsistent."""


class SchemaError(InfiAlignError):
    """Raised when a record cannot be mapped to the canonical schema."""


class OptionalDependencyError(InfiAlignError):
    """Raised when an explicitly enabled feature lacks a dependency."""

