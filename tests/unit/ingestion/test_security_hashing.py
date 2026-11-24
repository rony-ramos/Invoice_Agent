"""Allowlist de dominios, rutas/claves seguras, saneamiento de texto y hashes."""

from __future__ import annotations

import hashlib

import pytest
from fakes import SHA, sha256

from invoice_agent.ingestion.errors import ConfigError, SecurityError
from invoice_agent.ingestion.hashing import StreamDigest, normalize_sha256
from invoice_agent.ingestion.security import (
    DomainAllowlist,
    assert_unique_blob_paths,
    build_blob_key,
    parse_domain_list,
    redact_url,
    safe_relative_path,
    safe_segment,
    sanitize_text,
    to_blob_relative_path,
)

ALLOW = DomainAllowlist(["huggingface.co", "*.hf.co", "api.roboflow.com"])


@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co/datasets/a/b",
        "https://cdn-lfs.hf.co/repos/x",
        "https://api.roboflow.com/ws/proj/1",
        "https://HuggingFace.co:443/x",
    ],
)
def test_allowlist_accepts_expected_urls(url: str) -> None:
    assert ALLOW.check_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "http://huggingface.co/x",  # sin TLS
        "ftp://huggingface.co/x",
        "https://evilhuggingface.co/x",  # coincidencia parcial del nombre
        "https://huggingface.co.evil.com/x",  # el dominio permitido como prefijo
        "https://hf.co/x",  # `*.hf.co` no admite el dominio raiz
        "https://user:pw@huggingface.co/x",  # credenciales embebidas
        "https://huggingface.co:8443/x",  # puerto no estandar
        "https://127.0.0.1/x",  # IP literal
        "https://[::1]/x",
        "https://169.254.169.254/latest/meta-data",
        "https:///x",
        "https://localhost/x",
    ],
)
def test_allowlist_rejects_dangerous_urls(url: str) -> None:
    with pytest.raises(SecurityError):
        ALLOW.check_url(url)


@pytest.mark.parametrize("pattern", ["*.com", "*", "https://a.com", "a.com/x", "a*.com", ""])
def test_allowlist_rejects_unsafe_patterns(pattern: str) -> None:
    with pytest.raises(ConfigError):
        DomainAllowlist([pattern])


def test_parse_domain_list_ignores_blanks() -> None:
    assert parse_domain_list("a.example.com, ,*.b.example.com").is_allowed("x.b.example.com")


@pytest.mark.parametrize(
    "path",
    [
        "../evil.txt",
        "a/../../evil",
        "/etc/passwd",
        "C:/Windows/x",
        "a\\b.txt",
        "a//b",
        "a/./b",
        "a/b/",
        "",
        "a\x00b",
        "con trol\x07.txt",
        "name.",
        " leading",
        "x" * 300,
    ],
)
def test_safe_relative_path_rejects_traversal_and_oddities(path: str) -> None:
    with pytest.raises(SecurityError):
        safe_relative_path(path)


def test_safe_relative_path_accepts_normal_and_unicode_names() -> None:
    assert safe_relative_path("train/img_001.png") == ("train", "img_001.png")
    assert safe_relative_path("recibos/ñandú 01.jpg") == ("recibos", "ñandú 01.jpg")


def test_safe_segment_rejects_dotdot() -> None:
    with pytest.raises(SecurityError):
        safe_segment("..")


def test_build_blob_key_joins_and_limits_length() -> None:
    assert build_blob_key(["DS-03", "abc", "original"], "a/b.png") == "DS-03/abc/original/a/b.png"
    with pytest.raises(SecurityError):
        build_blob_key(["a"], "/".join(["x" * 200] * 6))
    with pytest.raises(SecurityError):
        build_blob_key(["a", ".."], "b")


# --- nombres remotos con `<` y `>` (CATMuS) -----------------------------------------

CATMUS = "data/train/L<spa>.C<18>.T<handwritten>.nobs_Araucania.H<cd859>.Part<0>.parquet"
CATMUS_BLOB = "data/train/L_spa_.C_18_.T_handwritten_.nobs_Araucania.H_cd859_.Part_0_.parquet"


def test_angle_brackets_are_rejected_by_default_and_allowed_only_for_remote_names() -> None:
    with pytest.raises(SecurityError):
        safe_relative_path(CATMUS)  # por defecto sigue siendo estricto
    with pytest.raises(SecurityError):
        safe_segment("L<spa>")
    with pytest.raises(SecurityError):
        safe_segment("a>b")
    parts = safe_relative_path(CATMUS, allow_angle_brackets=True)
    assert parts[:2] == ("data", "train") and parts[-1].startswith("L<spa>.C<18>")
    assert safe_segment("L<spa>", allow_angle_brackets=True) == "L<spa>"


@pytest.mark.parametrize(
    "path",
    [
        "../x<a>",
        "a/../b<c>",
        "a/./b<c>",
        "/abs<a>",
        "a\\b<c>",
        "a//b<c>",
        "a/<b>/",
        "a\x00<b>",
        "a\x1f<b>",
        "a\x7f<b>",
        "C:/x<a>",
        "C:x<a>",
        "a/b<c> ",
        " a/b<c>",
        "a/b<c>.",
        "a/b<c>:stream",
        'a/b<"c">',
        "a/b<c>|d",
        "a/b<c>*",
        "x" * 300 + "<a>",
        "<a>/" * 400,
    ],
)
def test_remote_mode_keeps_every_other_path_protection(path: str) -> None:
    with pytest.raises(SecurityError):
        safe_relative_path(path, allow_angle_brackets=True)


def test_blob_path_replaces_angle_brackets_deterministically() -> None:
    assert to_blob_relative_path(CATMUS) == CATMUS_BLOB
    assert to_blob_relative_path(CATMUS) == to_blob_relative_path(CATMUS)
    assert to_blob_relative_path("plain/name.png") == "plain/name.png"  # sin cambios si no hay
    assert "<" not in to_blob_relative_path(CATMUS) and ">" not in to_blob_relative_path(CATMUS)
    assert safe_relative_path(to_blob_relative_path(CATMUS))  # pasa las reglas ESTRICTAS


def test_blob_keys_never_accept_angle_brackets_even_after_the_remote_relaxation() -> None:
    key = build_blob_key(["DS-04", SHA, "original"], to_blob_relative_path(CATMUS))
    assert key == f"DS-04/{SHA}/original/{CATMUS_BLOB}"
    with pytest.raises(SecurityError):
        build_blob_key(["DS-04", SHA, "original"], CATMUS)
    with pytest.raises(SecurityError):
        build_blob_key(["DS-04", "<x>"], "a.png")
    with pytest.raises(SecurityError):
        to_blob_relative_path("../a<b>")  # el saneado no vuelve segura una ruta hostil


def test_sanitized_blob_path_collisions_are_detected() -> None:
    assert_unique_blob_paths([("L<spa>.p", "L_spa_.p"), ("L<fra>.p", "L_fra_.p")])
    with pytest.raises(SecurityError, match="colision"):
        assert_unique_blob_paths([("L<spa>.p", "L_spa_.p"), ("L_spa_.p", "L_spa_.p")])
    with pytest.raises(SecurityError, match="colision"):
        assert_unique_blob_paths([("a<b>", "a_b_"), ("a>b<", "a_b_")])


def test_redact_url_drops_query_credentials_and_fragment() -> None:
    redacted = redact_url("https://user:pw@api.roboflow.com/a/b?api_key=SECRET#frag")
    assert redacted == "https://api.roboflow.com/a/b"
    assert "SECRET" not in redacted


def test_sanitize_text_strips_controls_and_truncates() -> None:
    assert sanitize_text("a\nb\x1b[31mc\r") == "a b [31mc"
    assert len(sanitize_text("x" * 1000, 50)) == 50


def test_stream_digest_matches_hashlib() -> None:
    digest = StreamDigest()
    for chunk in (b"hello ", b"world"):
        digest.update(chunk)
    assert digest.size == 11
    assert digest.sha256_hex == sha256(b"hello world")
    assert digest.md5_digest == hashlib.md5(b"hello world", usedforsecurity=False).digest()
    assert len(digest.md5_b64) == 24


def test_normalize_sha256() -> None:
    good = "A" * 64
    assert normalize_sha256(good) == "a" * 64
    assert normalize_sha256("abc") is None
    assert normalize_sha256(None) is None
    assert normalize_sha256(123) is None
