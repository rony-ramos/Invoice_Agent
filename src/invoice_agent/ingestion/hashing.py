"""Hashes en streaming: SHA-256 (integridad/dedup) y MD5 (solo Content-MD5 de Azure)."""

from __future__ import annotations

import base64
import hashlib
import re

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class StreamDigest:
    """Acumula SHA-256 y MD5 sobre un flujo sin guardar el contenido."""

    def __init__(self) -> None:
        self._sha256 = hashlib.sha256()
        # MD5 no se usa con fines de seguridad: Azure Blob lo exige como Content-MD5
        # para verificar la transferencia. La integridad real es SHA-256.
        self._md5 = hashlib.md5(usedforsecurity=False)
        self.size = 0

    def update(self, data: bytes) -> None:
        self._sha256.update(data)
        self._md5.update(data)
        self.size += len(data)

    @property
    def sha256_hex(self) -> str:
        return self._sha256.hexdigest()

    @property
    def md5_digest(self) -> bytes:
        return self._md5.digest()

    @property
    def md5_b64(self) -> str:
        return base64.b64encode(self._md5.digest()).decode("ascii")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_sha256(value: object) -> str | None:
    """Devuelve el SHA-256 en minusculas si es valido; None si no lo es."""
    if not isinstance(value, str):
        return None
    candidate = value.strip().lower()
    return candidate if _SHA256.match(candidate) else None
