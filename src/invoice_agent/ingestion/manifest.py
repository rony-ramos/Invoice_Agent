"""Manifiesto versionado de una ejecucion de ingestion (procedencia, hashes y limites)."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from invoice_agent.ingestion import PIPELINE_VERSION

MANIFEST_VERSION = 1


def canonical_json(obj: Any) -> bytes:
    """JSON determinista (claves ordenadas, UTF-8, sin espacios) para hashear y versionar."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


class ManifestBuilder:
    """Acumula los archivos de una ejecucion y produce el manifiesto final."""

    def __init__(
        self,
        *,
        run_id: str,
        dataset: dict[str, Any],
        source: dict[str, Any],
        limits: dict[str, Any],
        started: datetime,
    ) -> None:
        self._run_id = run_id
        self._dataset = dataset
        self._source = source
        self._limits = limits
        self._started = started
        self._files: list[dict[str, Any]] = []
        self._sections: dict[str, Any] = {}
        self._notes: list[str] = []

    def add_file(
        self,
        *,
        role: str,
        path: str,
        container: str | None,
        key: str | None,
        size: int | None,
        sha256: str | None,
        md5_b64: str | None,
        status: str,
        content_type: str | None = None,
        derived_from: dict[str, Any] | None = None,
        validation: dict[str, Any] | None = None,
        reason: str | None = None,
        expected_sha256: str | None = None,
        source_path: str | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "role": role,
            "path": path,
            "blob": {"container": container, "key": key} if container and key else None,
            "size": size,
            "sha256": sha256,
            "md5_b64": md5_b64,
            "status": status,
        }
        for name, value in (
            ("content_type", content_type),
            ("derived_from", derived_from),
            ("validation", validation),
            ("reason", reason),
            ("expected_sha256", expected_sha256),
            # Nombre remoto original (puede llevar `<`/`>`); `path` es el nombre saneado del Blob.
            ("source_path", source_path),
        ):
            if value is not None:
                entry[name] = value
        self._files.append(entry)

    def set_section(self, name: str, value: Any) -> None:
        self._sections[name] = value

    def add_note(self, note: str) -> None:
        self._notes.append(note)

    def build(self, *, finished: datetime, outcome: str) -> dict[str, Any]:
        files = sorted(self._files, key=lambda f: (f["role"], f["path"]))
        stored = [f for f in files if f["status"] in ("uploaded", "already_present")]
        manifest: dict[str, Any] = {
            "manifest_version": MANIFEST_VERSION,
            "pipeline_version": PIPELINE_VERSION,
            "run_id": self._run_id,
            "outcome": outcome,
            "started_utc": _iso(self._started),
            "finished_utc": _iso(finished),
            "dataset": self._dataset,
            "source": self._source,
            "limits": self._limits,
            "files": files,
            "totals": {
                "files_total": len(files),
                "files_stored": len(stored),
                "bytes_stored": sum(int(f["size"] or 0) for f in stored),
                "files_skipped": sum(1 for f in files if f["status"] in ("skipped", "rejected")),
            },
            "notes": self._notes,
        }
        manifest.update(self._sections)
        return manifest
