"""Jerarquia de errores del pipeline. Todos son fatales salvo que se indique lo contrario."""

from __future__ import annotations


class IngestionError(Exception):
    """Error base del pipeline de ingestion."""

    exit_code = 5


class ConfigError(IngestionError):
    """Configuracion ausente, invalida o insegura (p. ej. claves de Storage presentes)."""

    exit_code = 2


class SecurityError(IngestionError):
    """Entrada hostil: dominio no permitido, path traversal, Zip Slip, symlink, etc."""

    exit_code = 3


class LimitExceededError(IngestionError):
    """Se supero un limite duro (bytes, archivos, miembros de un archivo, pixeles)."""

    exit_code = 4


class IntegrityError(IngestionError):
    """El contenido no coincide con el hash o tamano esperado."""

    exit_code = 5


class AlreadyExistsError(IngestionError):
    """El blob ya existe (overwrite=False). Es la base de la idempotencia."""

    exit_code = 0


class DataValidationError(IngestionError):
    """Un archivo o anotacion no supera la validacion de formato."""

    exit_code = 5


class SourceError(IngestionError):
    """La fuente respondio algo inesperado (estado HTTP, forma del JSON, etc.)."""

    exit_code = 5


class NotPinnedError(IngestionError):
    """El catalogo no fija revision/version exacta: no se permite ingerir."""

    exit_code = 2
