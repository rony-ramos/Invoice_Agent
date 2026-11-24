"""Deteccion de duplicados exactos por SHA-256 (los casi-duplicados quedan fuera de alcance)."""

from __future__ import annotations


class DuplicateIndex:
    """Registra el primer archivo visto por hash y reporta los siguientes como duplicados."""

    def __init__(self, known: dict[str, str] | None = None) -> None:
        self._first: dict[str, str] = dict(known or {})
        self.duplicates: list[dict[str, str]] = []

    def check(self, sha256: str, location: str) -> str | None:
        """Devuelve la ubicacion del original si `sha256` ya se vio; si no, lo registra."""
        original = self._first.get(sha256)
        if original is None:
            self._first[sha256] = location
            return None
        if original != location:
            self.duplicates.append({"sha256": sha256, "original": original, "duplicate": location})
        return original

    def __len__(self) -> int:
        return len(self._first)
