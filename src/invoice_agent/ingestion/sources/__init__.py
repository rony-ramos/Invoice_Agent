"""Adaptadores de fuentes externas (Hugging Face, Roboflow)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from invoice_agent.ingestion.catalog import DatasetEntry


@dataclass(frozen=True)
class RemoteFile:
    """Archivo remoto candidato a ingerirse. Todos sus campos son datos no confiables."""

    path: str  # ruta relativa ya validada
    url: str
    size: int | None
    sha256: str | None  # hash esperado si la fuente lo publica
    kind: str = "data"  # "data" | "card" | "export"


@dataclass
class SourcePlan:
    kind: str
    revision: str | None
    files: list[RemoteFile] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    declared: dict[str, Any] = field(default_factory=dict)  # metadatos declarados (sin verificar)
    notes: list[str] = field(default_factory=list)

    @property
    def total_bytes(self) -> int | None:
        """Suma de tamanos; None si algun archivo no informa tamano."""
        if any(f.size is None for f in self.files):
            return None
        return sum(int(f.size or 0) for f in self.files)


class Source(Protocol):
    def plan(self, entry: DatasetEntry) -> SourcePlan: ...

    token_hosts: frozenset[str]

    def bearer_token(self) -> str | None: ...
