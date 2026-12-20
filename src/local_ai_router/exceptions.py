"""Domain exceptions for the local AI router."""

from __future__ import annotations


class RouterError(Exception):
    """Base exception for the local AI router."""


class ConfigError(RouterError):
    """Raised when router configuration cannot be loaded or fails validation."""


class InvalidInputError(RouterError):
    """Raised when input context is invalid or exceeds configured limits."""


class ProviderError(RouterError):
    """Raised when a route provider fails to connect, resolve a model, or generate a response."""
