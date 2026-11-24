"""AzureBlobSink con un cliente falso: sin red ni credenciales reales."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import pytest
from fakes import REPO_ROOT, sha256

pytest.importorskip("azure.storage.blob")
pytest.importorskip("azure.identity")

from azure.core import MatchConditions  # noqa: E402
from azure.core.exceptions import ResourceExistsError  # noqa: E402

from invoice_agent.ingestion import sinks  # noqa: E402
from invoice_agent.ingestion.errors import (  # noqa: E402
    AlreadyExistsError,
    IntegrityError,
    LimitExceededError,
)
from invoice_agent.ingestion.sinks import AzureBlobSink, BlobRef, build_azure_sink  # noqa: E402

REF = BlobRef("raw", "DS-03/rev/original/a.bin")


class FakeBlob:
    def __init__(self, *, exists: bool = False, commit_error: Exception | None = None) -> None:
        self._exists = exists
        self._commit_error = commit_error
        self.staged: list[tuple[str, bytes, bool]] = []
        self.commit: dict[str, Any] | None = None

    def exists(self) -> bool:
        return self._exists

    def stage_block(self, *, block_id: str, data: bytes, validate_content: bool) -> None:
        self.staged.append((block_id, bytes(data), validate_content))

    def commit_block_list(self, blocks: list[Any], **kwargs: Any) -> None:
        if self._commit_error:
            raise self._commit_error
        self.commit = {"blocks": blocks, **kwargs}


class FakeService:
    def __init__(self, blob: FakeBlob) -> None:
        self.blob = blob
        self.requested: tuple[str, str] | None = None

    def get_blob_client(self, container: str, blob: str) -> FakeBlob:
        self.requested = (container, blob)
        return self.blob


def _sink(blob: FakeBlob, block_size: int = 4) -> AzureBlobSink:
    return AzureBlobSink(FakeService(blob), block_size=block_size)


def test_upload_uses_validated_blocks_and_create_only_commit() -> None:
    blob = FakeBlob()
    data = b"0123456789"
    result = _sink(blob).upload_stream(
        REF,
        iter((data[:3], data[3:7], data[7:])),
        max_bytes=100,
        expected_sha256=sha256(data),
        content_type="text/plain",
        metadata={"dataset_id": "DS-03"},
    )
    assert b"".join(s[1] for s in blob.staged) == data
    assert [len(s[1]) for s in blob.staged] == [4, 4, 2]
    assert all(s[2] is True for s in blob.staged)  # validate_content=True (Content-MD5 por bloque)
    assert blob.commit is not None
    assert blob.commit["match_condition"] == MatchConditions.IfMissing  # If-None-Match: *
    assert (
        bytes(blob.commit["content_settings"].content_md5)
        == hashlib.md5(  # noqa: S324
            data, usedforsecurity=False
        ).digest()
    )
    assert blob.commit["metadata"] == {"dataset_id": "DS-03", "sha256": sha256(data)}
    assert (result.size, result.sha256, result.status) == (10, sha256(data), "uploaded")


def test_existing_blob_is_never_staged_or_overwritten() -> None:
    blob = FakeBlob(exists=True)
    with pytest.raises(AlreadyExistsError):
        _sink(blob).upload_stream(REF, iter((b"data",)), max_bytes=100)
    assert blob.staged == [] and blob.commit is None


def test_race_on_commit_is_reported_as_already_exists() -> None:
    blob = FakeBlob(commit_error=ResourceExistsError("exists"))
    with pytest.raises(AlreadyExistsError):
        _sink(blob).upload_stream(REF, iter((b"data",)), max_bytes=100)


def test_hash_mismatch_is_detected_before_commit() -> None:
    blob = FakeBlob()
    with pytest.raises(IntegrityError):
        _sink(blob).upload_stream(REF, iter((b"data",)), max_bytes=100, expected_sha256="0" * 64)
    assert blob.commit is None  # los bloques sin confirmar no publican nada


def test_size_limit_is_enforced_before_commit() -> None:
    blob = FakeBlob()
    with pytest.raises(LimitExceededError):
        _sink(blob).upload_stream(REF, iter((b"x" * 10, b"y" * 10)), max_bytes=15)
    assert blob.commit is None


def test_build_azure_sink_uses_managed_identity_only(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class FakeCredential:
        def __init__(self, **kwargs: Any) -> None:
            seen["credential_kwargs"] = kwargs

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            seen["client_kwargs"] = kwargs

    monkeypatch.setattr("azure.identity.ManagedIdentityCredential", FakeCredential)
    monkeypatch.setattr("azure.storage.blob.BlobServiceClient", FakeClient)
    build_azure_sink("https://acct.blob.core.windows.net", "client-guid")
    assert seen["credential_kwargs"] == {"client_id": "client-guid"}
    assert seen["client_kwargs"]["account_url"] == "https://acct.blob.core.windows.net"
    assert isinstance(seen["client_kwargs"]["credential"], FakeCredential)


def test_no_key_or_sas_authentication_path_exists_in_source() -> None:
    forbidden = re.compile(
        r"account_key|connection_string|from_connection_string|generate_\w*sas|sas_token|listKeys",
        re.IGNORECASE,
    )
    package = Path(REPO_ROOT / "src" / "invoice_agent" / "ingestion")
    for path in package.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        # config.py lista los nombres PROHIBIDOS de variables de entorno a proposito
        if path.name == "config.py":
            continue
        assert not forbidden.search(text), path.name
    assert "ManagedIdentityCredential" in Path(sinks.__file__).read_text(encoding="utf-8")
