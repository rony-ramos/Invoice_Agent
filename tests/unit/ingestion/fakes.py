"""Dobles de prueba: destino en memoria, sesion HTTP falsa y constructores de datos.

Ninguna prueba toca la red, Azure ni el disco local.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from invoice_agent.ingestion.catalog import DatasetEntry, load_catalog
from invoice_agent.ingestion.config import Settings
from invoice_agent.ingestion.errors import (
    AlreadyExistsError,
    IntegrityError,
    LimitExceededError,
)
from invoice_agent.ingestion.hashing import StreamDigest
from invoice_agent.ingestion.http import SafeHttpClient
from invoice_agent.ingestion.pipeline import RunContext
from invoice_agent.ingestion.security import DomainAllowlist
from invoice_agent.ingestion.sinks import BlobRef, UploadResult

REPO_ROOT = Path(__file__).resolve().parents[3]
CATALOG_PATH = REPO_ROOT / "data" / "catalog" / "datasets.yaml"
MANIFEST_SCHEMA_PATH = REPO_ROOT / "data" / "schemas" / "manifest.json"
PUBLIC_IP = "93.184.216.34"
SHA = "0123456789abcdef0123456789abcdef01234567"  # SHA de commit de prueba (40 hex)
FIXED_NOW = datetime(2026, 1, 15, 12, 0, 0, tzinfo=UTC)

BASE_ENV = {
    "AZURE_STORAGE_ACCOUNT_NAME": "sttestaccount01",
    "AZURE_CLIENT_ID": "00000000-0000-0000-0000-000000000001",
    "AZURE_STORAGE_CONTAINER_RAW": "raw",
    "AZURE_STORAGE_CONTAINER_CURATED": "curated",
    "AZURE_STORAGE_CONTAINER_ANNOTATIONS": "annotations",
    "AZURE_STORAGE_CONTAINER_ARTIFACTS": "artifacts",
    "INGEST_ALLOWED_DOMAINS": "huggingface.co,*.huggingface.co,*.hf.co,api.roboflow.com",
    "INGEST_CATALOG_PATH": str(CATALOG_PATH),
    "INGEST_RUN_ID": "run-0001",
}


def make_env(**overrides: str) -> dict[str, str]:
    return {**BASE_ENV, **overrides}


def make_settings(**overrides: Any) -> Settings:
    settings = Settings.from_env(BASE_ENV)
    return replace(settings, **overrides) if overrides else settings


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class MemorySink:
    """Destino en memoria con la misma semantica que AzureBlobSink (sin sobrescritura)."""

    def __init__(self) -> None:
        self.blobs: dict[tuple[str, str], bytes] = {}
        self.metadata: dict[tuple[str, str], dict[str, str]] = {}
        self.upload_calls = 0

    def _key(self, ref: BlobRef) -> tuple[str, str]:
        return (ref.container, ref.key)

    def exists(self, ref: BlobRef) -> bool:
        return self._key(ref) in self.blobs

    def size(self, ref: BlobRef) -> int:
        return len(self.blobs[self._key(ref)])

    def read_range(self, ref: BlobRef, offset: int, length: int) -> bytes:
        return self.blobs[self._key(ref)][offset : offset + length]

    def get_metadata(self, ref: BlobRef) -> dict[str, str]:
        return dict(self.metadata[self._key(ref)])

    def upload_stream(
        self,
        ref: BlobRef,
        chunks: Iterable[bytes],
        *,
        max_bytes: int,
        expected_sha256: str | None = None,
        content_type: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> UploadResult:
        self.upload_calls += 1
        if self.exists(ref):
            raise AlreadyExistsError(f"el blob ya existe: {ref}")
        digest = StreamDigest()
        buffer = bytearray()
        for chunk in chunks:
            digest.update(chunk)
            if digest.size > max_bytes:
                raise LimitExceededError("limite de bytes")
            buffer.extend(chunk)
        if expected_sha256 is not None and digest.sha256_hex != expected_sha256:
            raise IntegrityError("SHA-256 no coincide")
        self.blobs[self._key(ref)] = bytes(buffer)
        self.metadata[self._key(ref)] = {**(metadata or {}), "sha256": digest.sha256_hex}
        return UploadResult(ref, digest.size, digest.sha256_hex, digest.md5_b64, "uploaded")

    def keys(self, container: str) -> list[str]:
        return sorted(key for (cont, key) in self.blobs if cont == container)

    def get_json(self, container: str, key: str) -> Any:
        return json.loads(self.blobs[(container, key)])


class FakeResponse:
    def __init__(
        self, status: int = 200, body: bytes = b"", headers: dict[str, str] | None = None
    ) -> None:
        self.status_code = status
        self._body = body
        self.headers: dict[str, str] = dict(headers or {})
        if status == 200 and "Content-Length" not in self.headers:
            self.headers["Content-Length"] = str(len(body))
        self.closed = False

    def iter_content(self, chunk_size: int) -> Iterable[bytes]:
        for start in range(0, len(self._body), chunk_size):
            yield self._body[start : start + chunk_size]

    def close(self) -> None:
        self.closed = True


class FakeSession:
    """Sesion `requests` falsa. `routes` mapea URL -> (status, body, headers)."""

    def __init__(self, routes: dict[str, tuple[int, bytes, dict[str, str]]] | None = None) -> None:
        self.routes = dict(routes or {})
        self.calls: list[dict[str, Any]] = []

    def add_json(self, url: str, payload: Any) -> None:
        self.routes[url] = (200, json.dumps(payload).encode(), {})

    def add_bytes(self, url: str, body: bytes, headers: dict[str, str] | None = None) -> None:
        self.routes[url] = (200, body, headers or {})

    def add_redirect(self, url: str, location: str, status: int = 302) -> None:
        self.routes[url] = (status, b"", {"Location": location})

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        status, body, headers = self.routes.get(url, (404, b"", {}))
        return FakeResponse(status, body, headers)

    @property
    def urls(self) -> list[str]:
        return [call["url"] for call in self.calls]


def public_resolver(host: str) -> list[str]:
    return [PUBLIC_IP]


def make_client(session: FakeSession, *, patterns: Iterable[str] | None = None) -> SafeHttpClient:
    allow = DomainAllowlist(
        patterns or ["huggingface.co", "*.huggingface.co", "*.hf.co", "api.roboflow.com"]
    )
    return SafeHttpClient(allow, session=session, resolver=public_resolver)


def load_entry(dataset_id: str, **overrides: Any) -> DatasetEntry:
    entry = load_catalog(CATALOG_PATH)[dataset_id]
    return replace(entry, **overrides) if overrides else entry


def make_context(
    session: FakeSession, sink: MemorySink | None = None, **settings_overrides: Any
) -> RunContext:
    return RunContext(
        settings=make_settings(**settings_overrides),
        sink=sink or MemorySink(),
        client=make_client(session),
        now=lambda: FIXED_NOW,
    )


def make_zip(members: dict[str, bytes], *, compression: int = zipfile.ZIP_DEFLATED) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        for name, data in members.items():
            archive.writestr(zipfile.ZipInfo(name), data, compress_type=compression)
    return buffer.getvalue()


def make_png(width: int = 8, height: int = 8, color: int = 0) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("L", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def hf_api_url(repo: str, revision: str) -> str:
    return f"https://huggingface.co/api/datasets/{repo}/revision/{revision}?blobs=true"


def hf_file_url(repo: str, revision: str, path: str) -> str:
    """URL de descarga esperada: el nombre ORIGINAL codificado por segmento (`<` -> %3C)."""
    encoded = "/".join(quote(part, safe="") for part in path.split("/"))
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{encoded}"


def catmus_name(lang: str, split: str = "train", part: int = 0) -> str:
    """Nombre REMOTO estilo CATMuS/modern: lleva `<` y `>` (p. ej. `L<spa>`)."""
    return (
        f"data/{split}/L<{lang}>.C<18>.T<handwritten>.nobs_Araucania.H<cd859>.Part<{part}>.parquet"
    )


def catmus_blob(lang: str, split: str = "train", part: int = 0) -> str:
    """Ruta de Blob esperada para `catmus_name`: cada `<` y `>` pasa a `_`."""
    return (
        f"data/{split}/L_{lang}_.C_18_.T_handwritten_.nobs_Araucania.H_cd859_.Part_{part}_.parquet"
    )


def register_hf_listing(
    session: FakeSession, repo: str, sizes: dict[str, int], *, revision: str = SHA
) -> None:
    """Registra SOLO el listado (nombres y tamanos) de un repo: sin contenido descargable."""
    siblings = [
        {"rfilename": path, "size": size, "lfs": {"sha256": "ab" * 32, "size": size}}
        for path, size in sizes.items()
    ]
    session.add_json(hf_api_url(repo, revision), {"sha": revision, "siblings": siblings})


def register_hf_dataset(
    session: FakeSession,
    repo: str,
    files: dict[str, bytes],
    *,
    revision: str = SHA,
    lfs_hash_overrides: dict[str, str] | None = None,
    card_data: dict[str, Any] | None = None,
) -> None:
    """Registra la API y los archivos de un repo de Hugging Face falso."""
    overrides = lfs_hash_overrides or {}
    siblings = [
        {
            "rfilename": path,
            "size": len(data),
            "lfs": {"sha256": overrides.get(path, sha256(data)), "size": len(data)},
        }
        for path, data in files.items()
    ]
    session.add_json(
        hf_api_url(repo, revision),
        {"sha": revision, "siblings": siblings, "cardData": card_data or {}},
    )
    for path, data in files.items():
        session.add_bytes(hf_file_url(repo, revision, path), data)
