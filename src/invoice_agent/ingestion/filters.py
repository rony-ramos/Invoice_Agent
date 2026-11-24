"""Filtro selectivo de archivos por dataset (`source.include_patterns` del catalogo).

Glob SEGURO sobre la ruta remota (con `/`):
  - `*`  cualquier cadena dentro de UN segmento (no cruza `/`);
  - `?`  un caracter dentro de un segmento;
  - `**` solo como segmento completo: cero o mas segmentos.
Todo lo demas es literal (incluidos `<` y `>`). No hay clases `[...]` ni llaves `{...}`: los
patrones que las usen se rechazan al cargar el catalogo en lugar de interpretarse a medias.

El emparejamiento NO usa expresiones regulares: es un recorrido por segmentos con coste acotado
(`O(segmentos * largo_patron * largo_nombre)`), de modo que un nombre remoto hostil no puede
provocar backtracking catastrofico (ReDoS). Distingue mayusculas y minusculas.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from invoice_agent.ingestion.errors import ConfigError

MAX_PATTERNS = 50
MAX_PATTERN_CHARS = 200
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_UNSUPPORTED = frozenset("[]{}\\")
_GLOBSTAR = "**"


def _validate_pattern(pattern: object) -> str:
    if not isinstance(pattern, str) or not pattern.strip():
        raise ConfigError("include_patterns: cada patron debe ser un texto no vacio")
    if len(pattern) > MAX_PATTERN_CHARS:
        raise ConfigError(f"include_patterns: patron demasiado largo (max {MAX_PATTERN_CHARS})")
    if pattern != pattern.strip() or _CONTROL.search(pattern):
        raise ConfigError("include_patterns: el patron tiene espacios en los extremos o controles")
    if pattern.startswith("/"):
        raise ConfigError("include_patterns: el patron debe ser relativo (sin `/` inicial)")
    if any(char in _UNSUPPORTED for char in pattern):
        raise ConfigError("include_patterns: no se admiten `[ ]`, `{ }` ni `\\`")
    for segment in pattern.split("/"):
        if segment == "":
            raise ConfigError("include_patterns: segmentos vacios (`//` o `/` final) no validos")
        if segment in (".", ".."):
            raise ConfigError("include_patterns: `.` y `..` no estan permitidos")
        if _GLOBSTAR in segment and segment != _GLOBSTAR:
            raise ConfigError("include_patterns: `**` solo puede ser un segmento completo")
    return pattern


def _match_segment(pattern: str, text: str) -> bool:
    """Empareja un segmento con `*` y `?` (algoritmo iterativo, sin recursion ni regex)."""
    p = t = 0
    star = -1
    mark = 0
    while t < len(text):
        if p < len(pattern) and pattern[p] == "*":
            star, mark = p, t
            p += 1
        elif p < len(pattern) and (pattern[p] == "?" or pattern[p] == text[t]):
            p += 1
            t += 1
        elif star != -1:
            p = star + 1
            mark += 1
            t = mark
        else:
            return False
    while p < len(pattern) and pattern[p] == "*":
        p += 1
    return p == len(pattern)


class IncludeFilter:
    """Conjunto inmutable de patrones; `matches` es verdadero si ALGUNO coincide."""

    def __init__(self, patterns: Sequence[str]) -> None:
        if isinstance(patterns, str) or not isinstance(patterns, Sequence):
            raise ConfigError("include_patterns debe ser una lista de textos")
        if len(patterns) > MAX_PATTERNS:
            raise ConfigError(f"include_patterns: demasiados patrones (max {MAX_PATTERNS})")
        validated = tuple(_validate_pattern(p) for p in patterns)
        self.patterns: tuple[str, ...] = validated
        self._segments = tuple(tuple(p.split("/")) for p in validated)

    def __bool__(self) -> bool:
        return bool(self._segments)

    def matches(self, path: str) -> bool:
        segments = tuple(path.split("/"))
        return any(self._match(pattern, segments) for pattern in self._segments)

    @staticmethod
    def _match(pattern: tuple[str, ...], segments: tuple[str, ...]) -> bool:
        total = len(segments)
        positions = {0}  # indices de `segments` alcanzables tras consumir parte del patron
        for part in pattern:
            if part == _GLOBSTAR:
                positions = set(range(min(positions), total + 1))
            else:
                positions = {
                    j + 1 for j in positions if j < total and _match_segment(part, segments[j])
                }
            if not positions:
                return False
        return total in positions
