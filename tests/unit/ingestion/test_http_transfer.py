"""Cliente HTTP seguro y transferencia en streaming hacia el destino."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest
from fakes import (
    PUBLIC_IP,
    FakeSession,
    MemorySink,
    make_client,
    sha256,
)

from invoice_agent.ingestion.errors import (
    AlreadyExistsError,
    IntegrityError,
    LimitExceededError,
    SecurityError,
    SourceError,
)
from invoice_agent.ingestion.http import SafeHttpClient
from invoice_agent.ingestion.security import DomainAllowlist
from invoice_agent.ingestion.sinks import BlobRef
from invoice_agent.ingestion.transfer import ByteBudget, stream_download

URL = "https://huggingface.co/datasets/a/b/resolve/c/file.bin"
TOKEN_HOSTS = frozenset({"huggingface.co"})


def test_client_enforces_verify_and_no_auto_redirects() -> None:
    session = FakeSession()
    session.add_bytes(URL, b"data")
    response = make_client(session).open(URL)
    response.close()
    call = session.calls[0]
    assert call["verify"] is True
    assert call["allow_redirects"] is False
    assert call["stream"] is True
    assert call["headers"]["Accept-Encoding"] == "identity"


def test_client_rejects_disallowed_domain_before_any_request() -> None:
    session = FakeSession()
    with pytest.raises(SecurityError):
        make_client(session).open("https://evil.example.org/x")
    assert session.calls == []


def test_redirect_to_disallowed_host_is_blocked() -> None:
    session = FakeSession()
    session.add_redirect(URL, "https://evil.example.org/steal")
    with pytest.raises(SecurityError):
        make_client(session).open(URL, bearer_token="tok", token_hosts=TOKEN_HOSTS)
    assert session.urls == [URL]  # el segundo salto nunca se solicito


def test_redirect_to_allowed_host_followed_and_token_scoped() -> None:
    cdn = "https://cdn-lfs.hf.co/blob/1"
    session = FakeSession()
    session.add_redirect(URL, cdn)
    session.add_bytes(cdn, b"payload")
    make_client(session).open(URL, bearer_token="tok", token_hosts=TOKEN_HOSTS).close()
    assert session.calls[0]["headers"]["Authorization"] == "Bearer tok"
    assert "Authorization" not in session.calls[1]["headers"]  # el CDN no recibe el token


def test_token_is_never_placed_in_the_url() -> None:
    session = FakeSession()
    session.add_bytes(URL, b"x")
    make_client(session).open(URL, bearer_token="SECRETTOKEN", token_hosts=TOKEN_HOSTS).close()
    assert all("SECRETTOKEN" not in url for url in session.urls)


def test_host_resolving_to_private_address_is_rejected() -> None:
    session = FakeSession()
    session.add_bytes(URL, b"x")
    for address in ("10.0.0.5", "127.0.0.1", "169.254.169.254", "192.168.1.10"):
        client = SafeHttpClient(
            DomainAllowlist(["huggingface.co"]), session=session, resolver=lambda _h, a=address: [a]
        )
        with pytest.raises(SecurityError):
            client.open(URL)
    assert session.calls == []


def test_unresolvable_host_is_rejected() -> None:
    def failing(_host: str) -> list[str]:
        raise OSError("dns")

    client = SafeHttpClient(
        DomainAllowlist(["huggingface.co"]), session=FakeSession(), resolver=failing
    )
    with pytest.raises(SecurityError):
        client.open(URL)


def test_too_many_redirects_and_http_errors() -> None:
    session = FakeSession()
    session.add_redirect(URL, URL)
    with pytest.raises(SourceError):
        make_client(session).open(URL)
    other = FakeSession()
    other.routes[URL] = (500, b"", {})
    with pytest.raises(SourceError):
        make_client(other).open(URL)


def test_get_json_validates_and_limits() -> None:
    session = FakeSession()
    session.add_json(URL, {"ok": True})
    assert make_client(session).get_json(URL) == {"ok": True}
    session.add_bytes(URL, b"not json")
    with pytest.raises(SourceError):
        make_client(session).get_json(URL)
    session.add_bytes(URL, b"x" * 100)
    with pytest.raises(SourceError):
        make_client(session).get_json(URL, max_bytes=10)


def test_resolver_default_address_is_public() -> None:
    assert PUBLIC_IP == "93.184.216.34"


def _budget(total: int = 10_000, per_file: int = 5_000) -> ByteBudget:
    return ByteBudget(total, per_file)


def test_stream_download_stores_blob_with_integrity_and_metadata() -> None:
    body = b"abc" * 1000
    session, sink = FakeSession(), MemorySink()
    session.add_bytes(URL, body)
    ref = BlobRef("raw", "DS-03/r/original/file.bin")
    result = stream_download(
        make_client(session),
        URL,
        sink,
        ref,
        budget=_budget(),
        expected_sha256=sha256(body),
        expected_size=len(body),
        metadata={"dataset_id": "DS-03"},
        chunk_size=1024,
    )
    assert result.status == "uploaded"
    assert result.sha256 == sha256(body)
    assert sink.blobs[("raw", ref.key)] == body
    assert sink.get_metadata(ref)["sha256"] == sha256(body)
    assert sink.get_metadata(ref)["dataset_id"] == "DS-03"


def test_stream_download_is_idempotent_and_never_overwrites() -> None:
    session, sink = FakeSession(), MemorySink()
    session.add_bytes(URL, b"first")
    ref = BlobRef("raw", "k")
    stream_download(make_client(session), URL, sink, ref, budget=_budget())
    session.add_bytes(URL, b"changed upstream")
    with pytest.raises(AlreadyExistsError):
        stream_download(make_client(session), URL, sink, ref, budget=_budget())
    assert sink.blobs[("raw", "k")] == b"first"


def test_stream_download_hash_mismatch_publishes_nothing() -> None:
    session, sink = FakeSession(), MemorySink()
    session.add_bytes(URL, b"tampered")
    ref = BlobRef("raw", "k")
    with pytest.raises(IntegrityError):
        stream_download(
            make_client(session), URL, sink, ref, budget=_budget(), expected_sha256=sha256(b"orig")
        )
    assert not sink.exists(ref)


def test_stream_download_size_mismatch_is_rejected() -> None:
    session, sink = FakeSession(), MemorySink()
    session.add_bytes(URL, b"12345")
    with pytest.raises(IntegrityError):
        stream_download(
            make_client(session), URL, sink, BlobRef("raw", "k"), budget=_budget(), expected_size=9
        )


def test_stream_download_enforces_limits_before_and_during_transfer() -> None:
    sink = FakeSession(), MemorySink()
    session, store = sink
    session.add_bytes(URL, b"x" * 100)
    # Content-Length declarado por encima del tope: se rechaza sin subir nada
    with pytest.raises(LimitExceededError):
        stream_download(
            make_client(session), URL, store, BlobRef("raw", "a"), budget=_budget(per_file=50)
        )
    # Content-Length ausente/falso: el limite se aplica durante el streaming
    session.add_bytes(URL, b"x" * 100, {"Content-Length": "10"})
    with pytest.raises(LimitExceededError):
        stream_download(
            make_client(session), URL, store, BlobRef("raw", "b"), budget=_budget(per_file=50)
        )
    assert store.blobs == {}


def test_byte_budget_tracks_dataset_total() -> None:
    session, sink = FakeSession(), MemorySink()
    session.add_bytes(URL, b"x" * 60)
    budget = ByteBudget(100, 100)
    stream_download(make_client(session), URL, sink, BlobRef("raw", "1"), budget=budget)
    assert budget.remaining == 40
    with pytest.raises(LimitExceededError):
        stream_download(make_client(session), URL, sink, BlobRef("raw", "2"), budget=budget)
    assert not sink.exists(BlobRef("raw", "2"))
    with pytest.raises(LimitExceededError):
        stream_download(
            make_client(session), URL, sink, BlobRef("raw", "3"), budget=ByteBudget(100, 0)
        )


def test_download_never_writes_to_local_disk(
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
    session, sink = FakeSession(), MemorySink()
    session.add_bytes(URL, b"x" * 5000)
    stream_download(make_client(session), URL, sink, BlobRef("raw", "k"), budget=_budget())
    assert os.listdir(tmp_path) == []
