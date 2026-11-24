"""Transferencia en streaming de una URL a Blob (sin disco local) con limites y verificacion."""

from __future__ import annotations

from dataclasses import dataclass, field

from invoice_agent.ingestion.errors import IntegrityError, LimitExceededError
from invoice_agent.ingestion.http import SafeHttpClient
from invoice_agent.ingestion.sinks import BlobRef, BlobSink, UploadResult

DEFAULT_CHUNK_SIZE = 1024 * 1024


@dataclass
class ByteBudget:
    """Presupuesto de bytes de un dataset (MAX_BYTES_PER_DATASET) y tope por archivo."""

    max_total: int
    max_file: int
    consumed: int = field(default=0)

    @property
    def remaining(self) -> int:
        return self.max_total - self.consumed

    def file_cap(self) -> int:
        """Maximo permitido para el siguiente archivo."""
        return max(0, min(self.max_file, self.remaining))

    def consume(self, size: int) -> None:
        if self.consumed + size > self.max_total:
            raise LimitExceededError("se supero MAX_BYTES_PER_DATASET")
        self.consumed += size


def stream_download(
    client: SafeHttpClient,
    url: str,
    sink: BlobSink,
    ref: BlobRef,
    *,
    budget: ByteBudget,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    bearer_token: str | None = None,
    token_hosts: frozenset[str] = frozenset(),
    content_type: str | None = None,
    metadata: dict[str, str] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> UploadResult:
    """Descarga `url` y la sube a `ref` sin escribir en disco.

    Lanza AlreadyExistsError (idempotencia), LimitExceededError, IntegrityError o
    SecurityError. Ante un error el blob no queda publicado.
    """
    cap = budget.file_cap()
    if cap <= 0:
        raise LimitExceededError("sin presupuesto de bytes disponible")
    response = client.open(url, bearer_token=bearer_token, token_hosts=token_hosts)
    try:
        declared = response.headers.get("Content-Length")
        if declared is not None and declared.isdigit():
            if int(declared) > cap:
                raise LimitExceededError("Content-Length supera el limite permitido")
            if expected_size is not None and int(declared) != expected_size:
                raise IntegrityError("el tamano declarado no coincide con el esperado")
        result = sink.upload_stream(
            ref,
            response.iter_content(chunk_size),
            max_bytes=cap,
            expected_sha256=expected_sha256,
            content_type=content_type,
            metadata=metadata,
        )
    finally:
        response.close()
    if expected_size is not None and result.size != expected_size:
        raise IntegrityError("el tamano recibido no coincide con el esperado")
    budget.consume(result.size)
    return result
