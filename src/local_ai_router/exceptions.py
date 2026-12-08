"""Excepciones de dominio del enrutador local."""

from __future__ import annotations


class RouterError(Exception):
    """Error base del enrutador de IA local."""


class ConfigError(RouterError):
    """Error al cargar o validar la configuración del enrutador."""


class InvalidInputError(RouterError):
    """Error cuando el contexto de entrada es inválido o excede los límites."""
