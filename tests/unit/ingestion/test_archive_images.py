"""Extraccion segura de ZIP (Zip Slip, symlinks, bombas) y validacion de imagenes."""

from __future__ import annotations

import io
import os
import stat
import tempfile
import zipfile
from pathlib import Path

import pytest
from fakes import MemorySink, make_png, make_zip

from invoice_agent.ingestion.archive import (
    ArchiveLimits,
    RangeReader,
    _check_member,
    extract_zip,
)
from invoice_agent.ingestion.errors import (
    DataValidationError,
    LimitExceededError,
    SecurityError,
)
from invoice_agent.ingestion.images import is_image_name, validate_image
from invoice_agent.ingestion.sinks import BlobRef
from invoice_agent.ingestion.transfer import ByteBudget

PREFIX = ["DS-03", "rev", "extracted", "abc"]


def _extract(
    data: bytes,
    sink: MemorySink | None = None,
    *,
    limits: ArchiveLimits | None = None,
    budget: ByteBudget | None = None,
    validate: bool = False,
):
    sink = sink or MemorySink()
    result = extract_zip(
        io.BytesIO(data),
        sink=sink,
        container="curated",
        key_prefix=PREFIX,
        limits=limits or ArchiveLimits(),
        budget=budget or ByteBudget(10**9, 10**9),
        image_validator=(lambda b: validate_image(b, max_pixels=10_000)) if validate else None,
    )
    return result, sink


def test_extracts_members_with_hashes() -> None:
    result, sink = _extract(make_zip({"a/one.txt": b"1", "two.txt": b"22"}))
    assert {m.member_path for m in result.members} == {"a/one.txt", "two.txt"}
    assert all(m.status == "uploaded" and m.sha256 for m in result.members)
    assert sink.blobs[("curated", "DS-03/rev/extracted/abc/a/one.txt")] == b"1"


@pytest.mark.parametrize(
    "name",
    ["../evil.txt", "a/../../evil.txt", "/abs/evil.txt", "C:/evil.txt", "a/./b.txt", "a//b.txt"],
)
def test_zip_slip_and_path_traversal_are_rejected(name: str) -> None:
    sink = MemorySink()
    with pytest.raises(SecurityError):
        _extract(make_zip({"ok.txt": b"1", name: b"x"}), sink)
    # el archivo valido ya procesado no importa: lo relevante es que nada escapa del prefijo
    assert all(key.startswith("DS-03/rev/extracted/abc/") for (_c, key) in sink.blobs)


def test_backslash_names_are_rejected() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        info = zipfile.ZipInfo("placeholder.txt")
        info.filename = "a\\..\\evil.txt"  # evita la normalizacion de ZipInfo en Windows
        archive.writestr(info, b"x")
    with pytest.raises(SecurityError):
        _extract(buffer.getvalue())


def test_symlink_members_are_rejected() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        info = zipfile.ZipInfo("link")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, b"/etc/passwd")
    with pytest.raises(SecurityError):
        _extract(buffer.getvalue())


def test_encrypted_members_are_rejected() -> None:
    info = zipfile.ZipInfo("secret.txt")
    info.flag_bits = 0x1
    with pytest.raises(DataValidationError):
        _check_member(info, ArchiveLimits())


def test_case_insensitive_name_collisions_are_rejected() -> None:
    with pytest.raises(SecurityError):
        _extract(make_zip({"Img.png": b"1", "img.PNG": b"2"}))


def test_member_count_and_total_size_limits() -> None:
    members = {f"f{i}.txt": b"x" for i in range(5)}
    with pytest.raises(LimitExceededError):
        _extract(make_zip(members), limits=ArchiveLimits(max_members=3))
    with pytest.raises(LimitExceededError):
        _extract(make_zip({"a": b"x" * 100}), limits=ArchiveLimits(max_total_bytes=50))
    with pytest.raises(LimitExceededError):
        _extract(make_zip({"a": b"x" * 100}), limits=ArchiveLimits(max_member_bytes=50))


def test_decompression_bomb_ratio_is_rejected() -> None:
    bomb = make_zip({"zeros.bin": b"\x00" * (8 * 1024 * 1024)})  # ~8 MiB que comprimen ~8 KiB
    assert len(bomb) < 100 * 1024
    with pytest.raises(SecurityError):
        _extract(bomb)


def test_small_highly_compressible_files_are_not_flagged() -> None:
    result, _ = _extract(make_zip({"zeros.bin": b"\x00" * 200_000}))
    assert result.members[0].status == "uploaded"


def test_global_byte_budget_applies_to_extraction() -> None:
    with pytest.raises(LimitExceededError):
        _extract(make_zip({"a": b"x" * 80, "b": b"y" * 80}), budget=ByteBudget(100, 100))


def test_extraction_is_idempotent_and_does_not_overwrite() -> None:
    data = make_zip({"a.txt": b"1", "b.txt": b"2"})
    first, sink = _extract(data)
    second, _ = _extract(data, sink)
    assert {m.status for m in first.members} == {"uploaded"}
    assert {m.status for m in second.members} == {"already_present"}
    assert sink.blobs[("curated", "DS-03/rev/extracted/abc/a.txt")] == b"1"


def test_images_are_validated_and_invalid_ones_rejected() -> None:
    good = make_png(8, 8)
    bad = good[:20]  # imagen truncada
    big = make_png(200, 200)  # supera max_pixels=10_000
    data = make_zip(
        {"ok.png": good, "broken.png": bad, "huge.png": big, "fake.jpg": b"not an image"}
    )
    result, sink = _extract(data, validate=True)
    by_path = {m.member_path: m for m in result.members}
    assert by_path["ok.png"].status == "uploaded" and by_path["ok.png"].image is not None
    assert by_path["ok.png"].image.format == "PNG"
    for name in ("broken.png", "huge.png", "fake.jpg"):
        assert by_path[name].status == "rejected"
        assert by_path[name].ref is None
        assert ("curated", f"DS-03/rev/extracted/abc/{name}") not in sink.blobs


def test_oversized_image_member_is_rejected_by_size() -> None:
    data = make_zip({"a.png": make_png(8, 8)})
    result, _ = _extract(data, limits=ArchiveLimits(max_image_bytes=10), validate=True)
    assert result.members[0].reason == "image_too_large"


def test_invalid_zip_is_a_validation_error() -> None:
    with pytest.raises(DataValidationError):
        _extract(b"this is not a zip")


def test_range_reader_matches_in_memory_reads() -> None:
    payload = bytes(range(256)) * 40
    sink = MemorySink()
    ref = BlobRef("raw", "blob")
    sink.upload_stream(ref, iter((payload,)), max_bytes=len(payload))
    reader = RangeReader(sink, ref, window=100)
    assert reader.seekable() and reader.readable()
    reader.seek(500)
    assert reader.read(300) == payload[500:800]
    reader.seek(-10, io.SEEK_END)
    assert reader.read() == payload[-10:]
    reader.seek(0)
    assert reader.read() == payload
    with pytest.raises(ValueError):
        reader.seek(-1)


def test_extraction_over_range_reader_and_no_local_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*_a: object, **_k: object) -> None:
        raise AssertionError("no se permite crear archivos temporales locales")

    for name in (
        "NamedTemporaryFile",
        "mkstemp",
        "TemporaryFile",
        "SpooledTemporaryFile",
        "mkdtemp",
    ):
        monkeypatch.setattr(tempfile, name, forbidden)
    monkeypatch.chdir(tmp_path)
    sink = MemorySink()
    archive_ref = BlobRef("raw", "archive.zip")
    data = make_zip({"x.txt": b"hello", "img.png": make_png()})
    sink.upload_stream(archive_ref, iter((data,)), max_bytes=len(data))
    result = extract_zip(
        RangeReader(sink, archive_ref, window=64),
        sink=sink,
        container="curated",
        key_prefix=PREFIX,
        limits=ArchiveLimits(),
        budget=ByteBudget(10**9, 10**9),
        image_validator=lambda b: validate_image(b, max_pixels=10_000),
    )
    assert {m.status for m in result.members} == {"uploaded"}
    assert os.listdir(tmp_path) == []


# --- imagenes --------------------------------------------------------------


def test_is_image_name() -> None:
    assert is_image_name("a/b.JPG") and is_image_name("x.tiff")
    assert not is_image_name("notes.txt") and not is_image_name("noextension")


def test_validate_image_accepts_png_and_reports_metadata() -> None:
    info = validate_image(make_png(12, 7), max_pixels=1000)
    assert (info.format, info.width, info.height) == ("PNG", 12, 7)


def test_validate_image_rejects_pixel_bombs_without_decoding() -> None:
    with pytest.raises(DataValidationError):
        validate_image(make_png(100, 100), max_pixels=5000)


def test_validate_image_rejects_non_images_and_disallowed_formats() -> None:
    from PIL import Image

    with pytest.raises(DataValidationError):
        validate_image(b"GIF89a-not-really", max_pixels=1000)
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buffer, format="ICO")
    with pytest.raises(DataValidationError):
        validate_image(buffer.getvalue(), max_pixels=1000)
