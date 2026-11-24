"""Destino de los datos: Azure Blob con Managed Identity (sin claves ni SAS)."""

from __future__ import annotations

import base64
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol

from invoice_agent.ingestion.errors import (
    AlreadyExistsError,
    IntegrityError,
    LimitExceededError,
)
from invoice_agent.ingestion.hashing import StreamDigest

DEFAULT_BLOCK_SIZE = 4 * 1024 * 1024


@dataclass(frozen=True)
class BlobRef:
    container: str
    key: str

    def __str__(self) -> str:
        return f"{self.container}/{self.key}"


@dataclass(frozen=True)
class UploadResult:
    ref: BlobRef
    size: int
    sha256: str
    md5_b64: str
    status: str  # "uploaded" | "already_present"


class BlobSink(Protocol):
    """Contrato del destino. Las implementaciones DEBEN ser fail-closed y no sobrescribir."""

    def exists(self, ref: BlobRef) -> bool: ...

    def size(self, ref: BlobRef) -> int: ...

    def read_range(self, ref: BlobRef, offset: int, length: int) -> bytes: ...

    def get_metadata(self, ref: BlobRef) -> dict[str, str]: ...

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
        """Sube `chunks` sin sobrescribir.

        Lanza AlreadyExistsError si el blob existe, LimitExceededError si se supera
        `max_bytes` e IntegrityError si el SHA-256 no coincide; en esos dos ultimos
        casos el blob NO queda publicado.
        """
        ...


class AzureBlobSink:
    """Implementacion sobre `azure-storage-blob`.

    - Sube por bloques (`stage_block` con `validate_content=True`: el servicio
      verifica el Content-MD5 de cada bloque durante la transferencia).
    - Confirma con `commit_block_list` y `If-None-Match: *` (MatchConditions.IfMissing):
      nunca sobrescribe. El Content-MD5 del blob completo y el SHA-256 quedan
      registrados (propiedad y metadatos).
    - La verificacion de SHA-256/limite ocurre ANTES de confirmar: si falla, los
      bloques quedan sin confirmar (el servicio los descarta) y el blob no existe.
    """

    def __init__(self, service_client: Any, *, block_size: int = DEFAULT_BLOCK_SIZE) -> None:
        self._service = service_client
        self._block_size = block_size

    def _blob(self, ref: BlobRef) -> Any:
        return self._service.get_blob_client(container=ref.container, blob=ref.key)

    def exists(self, ref: BlobRef) -> bool:
        return bool(self._blob(ref).exists())

    def size(self, ref: BlobRef) -> int:
        return int(self._blob(ref).get_blob_properties().size)

    def read_range(self, ref: BlobRef, offset: int, length: int) -> bytes:
        return bytes(self._blob(ref).download_blob(offset=offset, length=length).readall())

    def get_metadata(self, ref: BlobRef) -> dict[str, str]:
        return dict(self._blob(ref).get_blob_properties().metadata or {})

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
        from azure.core import MatchConditions  # noqa: PLC0415
        from azure.core.exceptions import (  # noqa: PLC0415
            ResourceExistsError,
            ResourceModifiedError,
        )
        from azure.storage.blob import BlobBlock, ContentSettings  # noqa: PLC0415

        blob = self._blob(ref)
        if blob.exists():
            raise AlreadyExistsError(f"el blob ya existe: {ref}")

        digest = StreamDigest()
        block_ids: list[str] = []
        buffer = bytearray()

        def flush(data: bytes) -> None:
            block_id = base64.b64encode(f"{len(block_ids):08d}".encode("ascii")).decode("ascii")
            blob.stage_block(block_id=block_id, data=data, validate_content=True)
            block_ids.append(block_id)

        for chunk in chunks:
            digest.update(chunk)
            if digest.size > max_bytes:
                raise LimitExceededError(f"se supero el limite de {max_bytes} bytes en {ref}")
            buffer.extend(chunk)
            while len(buffer) >= self._block_size:
                flush(bytes(buffer[: self._block_size]))
                del buffer[: self._block_size]
        if buffer:
            flush(bytes(buffer))

        if expected_sha256 is not None and digest.sha256_hex != expected_sha256:
            raise IntegrityError(f"SHA-256 no coincide en {ref}")

        stored_metadata = {**(metadata or {}), "sha256": digest.sha256_hex}
        try:
            blob.commit_block_list(
                [BlobBlock(block_id=block_id) for block_id in block_ids],
                content_settings=ContentSettings(
                    content_type=content_type or "application/octet-stream",
                    content_md5=bytearray(digest.md5_digest),
                ),
                metadata=stored_metadata,
                match_condition=MatchConditions.IfMissing,
            )
        except (ResourceExistsError, ResourceModifiedError) as exc:
            raise AlreadyExistsError(f"el blob ya existe: {ref}") from exc
        return UploadResult(ref, digest.size, digest.sha256_hex, digest.md5_b64, "uploaded")


def build_azure_sink(account_url: str, managed_identity_client_id: str) -> AzureBlobSink:
    """Crea el sink con Managed Identity. No hay camino alternativo de autenticacion."""
    from azure.identity import ManagedIdentityCredential  # noqa: PLC0415
    from azure.storage.blob import BlobServiceClient  # noqa: PLC0415

    credential = ManagedIdentityCredential(client_id=managed_identity_client_id)
    return AzureBlobSink(BlobServiceClient(account_url=account_url, credential=credential))
