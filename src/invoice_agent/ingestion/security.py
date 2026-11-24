"""Controles de seguridad de entrada: dominios, rutas, claves de Blob y texto no confiable."""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from collections.abc import Iterable, Sequence
from urllib.parse import urlsplit

from invoice_agent.ingestion.errors import ConfigError, SecurityError

_LABEL = re.compile(r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_SEGMENT_FORBIDDEN = re.compile(r'[\x00-\x1f\x7f\\:*?"<>|]')
MAX_SEGMENT_BYTES = 255
MAX_KEY_BYTES = 900  # el limite de Azure es 1024; se deja margen para prefijos.


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return True


def _normalize_host(host: str) -> str:
    host = host.strip().rstrip(".").lower()
    if not host:
        raise SecurityError("host vacio")
    try:
        ascii_host = host.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise SecurityError("host con caracteres no validos") from exc
    labels = ascii_host.split(".")
    if not all(_LABEL.match(label) for label in labels):
        raise SecurityError("host con formato no valido")
    return ascii_host


class DomainAllowlist:
    """Lista de dominios permitidos: exactos (`a.example.com`) o `*.sufijo`.

    `*.example.com` admite subdominios pero NO el dominio raiz (listarlo aparte).
    """

    def __init__(self, patterns: Iterable[str]) -> None:
        exact: set[str] = set()
        suffixes: set[str] = set()
        for raw in patterns:
            pattern = raw.strip().lower()
            if not pattern:
                continue
            if any(ch in pattern for ch in "/:@ \t"):
                raise ConfigError("patron de dominio no valido: no incluir esquema, puerto ni ruta")
            if pattern.startswith("*."):
                base = pattern[2:]
                if base.count(".") < 1:
                    raise ConfigError("patron comodin demasiado amplio")
                suffixes.add(_normalize_host(base))
            elif "*" in pattern:
                raise ConfigError("el comodin solo se admite como prefijo '*.'")
            else:
                exact.add(_normalize_host(pattern))
        if not exact and not suffixes:
            raise ConfigError("la lista de dominios permitidos esta vacia")
        self._exact = frozenset(exact)
        self._suffixes = frozenset(suffixes)

    def is_allowed(self, host: str) -> bool:
        try:
            normalized = _normalize_host(host)
        except SecurityError:
            return False
        if _is_ip_literal(normalized):
            return False
        if normalized in self._exact:
            return True
        return any(normalized.endswith("." + suffix) for suffix in self._suffixes)

    def check_url(self, url: str) -> str:
        """Valida una URL de descarga y la devuelve sin cambios, o lanza SecurityError."""
        parts = urlsplit(url)
        if parts.scheme != "https":
            raise SecurityError("solo se permite https")
        if parts.username is not None or parts.password is not None:
            raise SecurityError("URL con credenciales embebidas")
        host = parts.hostname
        if not host:
            raise SecurityError("URL sin host")
        try:
            port = parts.port
        except ValueError as exc:
            raise SecurityError("puerto no valido") from exc
        if port not in (None, 443):
            raise SecurityError("puerto no permitido")
        if _is_ip_literal(host):
            raise SecurityError("hosts por IP literal no permitidos")
        if not self.is_allowed(host):
            raise SecurityError(f"dominio no permitido: {sanitize_text(host, 80)}")
        return url


def parse_domain_list(raw: str) -> DomainAllowlist:
    return DomainAllowlist(part for part in raw.split(","))


def redact_url(url: str) -> str:
    """Devuelve `https://host/ruta` sin credenciales, query ni fragmento (para logs)."""
    parts = urlsplit(url)
    host = parts.hostname or "?"
    return f"{parts.scheme}://{host}{parts.path}"


def sanitize_text(value: object, max_len: int = 200) -> str:
    """Limpia texto no confiable para registrarlo: sin control chars y acotado."""
    text = _CONTROL.sub(" ", str(value))
    text = " ".join(text.split())
    return text[:max_len]


def safe_segment(segment: str) -> str:
    """Valida un segmento de ruta/clave. Lanza SecurityError si es peligroso."""
    if not isinstance(segment, str) or segment == "":
        raise SecurityError("segmento vacio")
    segment = unicodedata.normalize("NFC", segment)
    if segment in (".", ".."):
        raise SecurityError("segmento relativo no permitido")
    if segment != segment.strip() or segment.endswith("."):
        raise SecurityError("segmento con espacios o punto al final")
    if _SEGMENT_FORBIDDEN.search(segment):
        raise SecurityError("segmento con caracteres no permitidos")
    if len(segment.encode("utf-8")) > MAX_SEGMENT_BYTES:
        raise SecurityError("segmento demasiado largo")
    return segment


def safe_relative_path(path: str) -> tuple[str, ...]:
    """Valida una ruta relativa con `/` (de un repo o de un archivo comprimido).

    Rechaza rutas absolutas, `..`, `.`, segmentos vacios, barras invertidas,
    letras de unidad (`C:`), NUL y caracteres de control. Nunca normaliza en
    silencio: una ruta sospechosa se rechaza.
    """
    if not isinstance(path, str) or not path:
        raise SecurityError("ruta vacia")
    if path.startswith("/") or "\\" in path or "\x00" in path:
        raise SecurityError("ruta absoluta o con separadores no permitidos")
    normalized = unicodedata.normalize("NFC", path)
    segments = tuple(safe_segment(part) for part in normalized.split("/"))
    if len("/".join(segments).encode("utf-8")) > MAX_KEY_BYTES:
        raise SecurityError("ruta demasiado larga")
    return segments


def build_blob_key(prefix: Sequence[str], relative_path: str | None = None) -> str:
    """Construye una clave de Blob segura a partir de un prefijo y una ruta relativa."""
    parts = [safe_segment(p) for p in prefix]
    if relative_path is not None:
        parts.extend(safe_relative_path(relative_path))
    key = "/".join(parts)
    if len(key.encode("utf-8")) > MAX_KEY_BYTES:
        raise SecurityError("clave de blob demasiado larga")
    return key
