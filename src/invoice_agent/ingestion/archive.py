"""Extraccion segura de archivos ZIP directamente desde Blob hacia Blob.

Protecciones: Zip Slip/Path Traversal (rutas validadas, nunca se escribe en disco),
symlinks, miembros cifrados, colisiones de nombres, bombas de descompresion (limites
de miembros, bytes por miembro/total y ratio) y declaraciones de tamano falsas.
"""

from __future__ import annotations

import io
import stat
import zipfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import IO

from invoice_agent.ingestion.errors import (
    AlreadyExistsError,
    DataValidationError,
    LimitExceededError,
    SecurityError,
)
from invoice_agent.ingestion.images import ImageInfo, is_image_name
from invoice_agent.ingestion.security import build_blob_key, safe_relative_path
from invoice_agent.ingestion.sinks import BlobRef, BlobSink
from invoice_agent.ingestion.transfer import ByteBudget

READ_CHUNK = 1024 * 1024
_RATIO_CHECK_MIN_BYTES = 1024 * 1024  # los archivos pequenos pueden comprimirse mucho sin riesgo


@dataclass(frozen=True)
class ArchiveLimits:
    max_members: int = 100_000
    max_member_bytes: int = 1024**3
    max_total_bytes: int = 5 * 1024**3
    max_ratio: int = 200
    max_image_bytes: int = 64 * 1024**2


@dataclass(frozen=True)
class ExtractedMember:
    member_path: str
    ref: BlobRef | None
    size: int
    sha256: str | None
    md5_b64: str | None
    status: str  # "uploaded" | "already_present" | "rejected"
    image: ImageInfo | None = None
    reason: str | None = None


@dataclass
class ExtractionResult:
    members: list[ExtractedMember] = field(default_factory=list)


class RangeReader(io.RawIOBase):
    """Archivo de solo lectura y seekable sobre un blob, usando lecturas por rango."""

    def __init__(self, sink: BlobSink, ref: BlobRef, *, window: int = READ_CHUNK) -> None:
        self._sink = sink
        self._ref = ref
        self._window = window
        self._size = sink.size(ref)
        self._pos = 0
        self._cache_start = 0
        self._cache = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        elif whence == io.SEEK_END:
            target = self._size + offset
        else:
            raise ValueError("whence no valido")
        if target < 0:
            raise ValueError("posicion negativa")
        self._pos = target
        return self._pos

    def readinto(self, buffer: bytearray | memoryview) -> int:  # type: ignore[override]
        want = len(buffer)
        if want == 0 or self._pos >= self._size:
            return 0
        end = min(self._pos + want, self._size)
        cache_end = self._cache_start + len(self._cache)
        if not (self._cache_start <= self._pos and end <= cache_end):
            length = min(max(want, self._window), self._size - self._pos)
            self._cache = self._sink.read_range(self._ref, self._pos, length)
            self._cache_start = self._pos
            end = min(end, self._cache_start + len(self._cache))
        chunk = self._cache[self._pos - self._cache_start : end - self._cache_start]
        buffer[: len(chunk)] = chunk
        self._pos += len(chunk)
        return len(chunk)


def _bounded_chunks(stream: IO[bytes], declared: int) -> Iterator[bytes]:
    """Lee un miembro en trozos y falla si entrega mas bytes de los declarados."""
    seen = 0
    while True:
        chunk = stream.read(READ_CHUNK)
        if not chunk:
            return
        seen += len(chunk)
        if seen > declared:
            raise SecurityError("el miembro entrega mas bytes de los declarados")
        yield chunk


def _check_member(info: zipfile.ZipInfo, limits: ArchiveLimits) -> tuple[str, ...]:
    parts = safe_relative_path(info.filename.rstrip("/") if info.is_dir() else info.filename)
    if info.flag_bits & 0x1:
        raise DataValidationError("miembro cifrado no admitido")
    if info.create_system == 3 and stat.S_ISLNK(info.external_attr >> 16):
        raise SecurityError("enlace simbolico dentro del archivo comprimido")
    if info.file_size > limits.max_member_bytes:
        raise LimitExceededError("miembro supera el limite de bytes")
    if (
        info.compress_size > 0
        and info.file_size > _RATIO_CHECK_MIN_BYTES
        and info.file_size / info.compress_size > limits.max_ratio
    ):
        raise SecurityError("ratio de compresion sospechoso (posible bomba de descompresion)")
    return parts


def extract_zip(
    reader: IO[bytes],
    *,
    sink: BlobSink,
    container: str,
    key_prefix: Sequence[str],
    limits: ArchiveLimits,
    budget: ByteBudget,
    image_validator: Callable[[bytes], ImageInfo] | None = None,
    metadata: dict[str, str] | None = None,
) -> ExtractionResult:
    """Extrae los miembros de un ZIP hacia `container/key_prefix/...` sin tocar disco."""
    result = ExtractionResult()
    try:
        archive = zipfile.ZipFile(reader)
    except zipfile.BadZipFile as exc:
        raise DataValidationError("archivo ZIP invalido") from exc
    with archive:
        infos = archive.infolist()
        if len(infos) > limits.max_members:
            raise LimitExceededError("demasiados miembros en el archivo comprimido")
        if sum(info.file_size for info in infos) > limits.max_total_bytes:
            raise LimitExceededError("el contenido descomprimido supera el limite total")
        seen: set[str] = set()
        for info in infos:
            parts = _check_member(info, limits)
            if info.is_dir():
                continue
            normalized = "/".join(parts)
            folded = normalized.casefold()
            if folded in seen:
                raise SecurityError("nombres duplicados o que colisionan en el archivo")
            seen.add(folded)
            ref = BlobRef(container, build_blob_key(key_prefix, normalized))
            cap = min(limits.max_member_bytes, budget.file_cap())
            image: ImageInfo | None = None
            with archive.open(info) as member:
                if image_validator is not None and is_image_name(normalized):
                    if info.file_size > limits.max_image_bytes:
                        result.members.append(
                            ExtractedMember(
                                normalized,
                                None,
                                info.file_size,
                                None,
                                None,
                                "rejected",
                                reason="image_too_large",
                            )
                        )
                        continue
                    data = b"".join(_bounded_chunks(member, info.file_size))
                    try:
                        image = image_validator(data)
                    except DataValidationError as exc:
                        result.members.append(
                            ExtractedMember(
                                normalized,
                                None,
                                len(data),
                                None,
                                None,
                                "rejected",
                                reason=f"invalid_image: {exc}",
                            )
                        )
                        continue
                    chunks: Iterator[bytes] = iter((data,))
                else:
                    chunks = _bounded_chunks(member, info.file_size)
                try:
                    upload = sink.upload_stream(ref, chunks, max_bytes=cap, metadata=metadata)
                except AlreadyExistsError:
                    props = sink.get_metadata(ref)
                    result.members.append(
                        ExtractedMember(
                            normalized,
                            ref,
                            sink.size(ref),
                            props.get("sha256"),
                            None,
                            "already_present",
                            image,
                        )
                    )
                    continue
            budget.consume(upload.size)
            result.members.append(
                ExtractedMember(
                    normalized,
                    ref,
                    upload.size,
                    upload.sha256,
                    upload.md5_b64,
                    upload.status,
                    image,
                )
            )
    return result
