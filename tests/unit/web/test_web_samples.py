"""Pruebas offline de las plantillas del dataset y del render HTML de la UI.

`hf_hub_download` siempre se sustituye por un doble que escribe archivos en `tmp_path`: estas
pruebas nunca abren sockets salientes ni leen el `HF_TOKEN` real.
"""

from __future__ import annotations

import json
import logging
import socket
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from invoice_agent.web.app import (
    REGION_COLORS,
    compare_with_expected,
    is_auto_accepted,
    region_legend_html,
    render_expected_card,
    render_kpi_cards,
    render_status_bar,
)
from invoice_agent.web.config import (
    DEFAULT_DIFFUSION_DATASET_REPO,
    DEFAULT_DIFFUSION_DATASET_REVISION,
    ConfigError,
    WebAppConfig,
)
from invoice_agent.web.samples import (
    DOWNLOAD_ERROR_MESSAGE,
    EXPECTED_FILE,
    INVOICE_SAMPLES,
    LINE_SAMPLES,
    SampleError,
    SampleRepository,
    _default_downloader,
    get_invoice_sample,
    invoice_sample_choices,
    line_sample_choices,
)

FAKE_TOKEN = "hf_fake_token_for_tests_only"  # noqa: S105 (valor ficticio de prueba)
SHA_B = "b" * 40


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HF_TOKEN", "DIFFUSION_DATASET_REPO", "DIFFUSION_DATASET_REVISION"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("acceso a red prohibido en pruebas unitarias")

    original_connect = socket.socket.connect

    def _guarded_connect(self: socket.socket, address: Any) -> Any:
        host = address[0] if isinstance(address, tuple) else address
        if host not in {"127.0.0.1", "::1", "localhost"}:
            raise AssertionError(f"acceso a red prohibido en pruebas unitarias: {host!r}")
        return original_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket, "create_connection", _blocked)


def _record(invoice_id: str, **extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "file": f"invoices/{invoice_id}.jpg",
        "invoice_id": invoice_id,
        "split": "test",
        "writer": 105,
        "layout": 0,
        "country": "Peru",
        "currency": "PEN",
        "invoice_number": "F001-99869",
        "invoice_date": "2025-02-16",
        "subtotal": 3874.3,
        "tax": 697.37,
        "total": 4571.67,
        "degrade": "clean",
        "rotation": 0,
        "fields": [
            {"key": "invoice_number", "text": "F001-99869", "bbox": [100.0, 40.0, 260.0, 80.0]},
            {"key": "invoice_date", "text": "16.02.2025", "bbox": [20.0, 120.0, 220.0, 160.0]},
            {"key": "client_name", "text": "Rosa Mendoza", "bbox": [20.0, 180.0, 200.0, 220.0]},
            {"key": "total", "text": "4,571.67", "bbox": [200.0, 240.0, 380.0, 290.0]},
        ],
    }
    base.update(extra)
    return base


class FakeHub:
    """Doble de `hf_hub_download`: escribe `expected.json` y JPEGs en un directorio local."""

    def __init__(self, root: Path, *, error: Exception | None = None) -> None:
        self.root = root
        self.error = error
        self.calls: list[dict[str, Any]] = []
        records = [_record(s.invoice_id) for s in INVOICE_SAMPLES]
        records.append(_record("S09_INV_99999"))  # no curada: se descarta
        records[2]["country"] = "Colombia"
        records[2]["currency"] = "COP"
        self.expected = records

    def __call__(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        path = self.root / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if kwargs["filename"].endswith(".json"):
            path.write_text(json.dumps(self.expected), encoding="utf-8")
        else:
            img = Image.new("RGB", (400, 320), "white")
            ImageDraw.Draw(img).rectangle((110, 50, 250, 70), fill="navy")
            img.save(path, format="JPEG")
        return str(path)


@pytest.fixture
def hub(tmp_path: Path) -> FakeHub:
    return FakeHub(tmp_path / "hf_cache")


@pytest.fixture
def repo(hub: FakeHub, monkeypatch: pytest.MonkeyPatch) -> SampleRepository:
    monkeypatch.setenv("HF_TOKEN", FAKE_TOKEN)
    return SampleRepository(
        DEFAULT_DIFFUSION_DATASET_REPO, DEFAULT_DIFFUSION_DATASET_REVISION, downloader=hub
    )


# --- Configuracion --------------------------------------------------------------------------


def test_config_diffusion_dataset_defaults_are_pinned_by_sha() -> None:
    cfg = WebAppConfig.from_env({})
    assert cfg.diffusion_dataset_repo == "prxhh/invoice-agent-diffusion-v1"
    assert cfg.diffusion_dataset_revision == "41372f5737d9edda4ee48d201c9576d559499adb"
    assert DEFAULT_DIFFUSION_DATASET_REVISION == cfg.diffusion_dataset_revision


def test_config_reads_diffusion_dataset_overrides() -> None:
    cfg = WebAppConfig.from_env(
        {"DIFFUSION_DATASET_REPO": "team/otro-dataset", "DIFFUSION_DATASET_REVISION": SHA_B}
    )
    assert cfg.diffusion_dataset_repo == "team/otro-dataset"
    assert cfg.diffusion_dataset_revision == SHA_B
    assert SampleRepository.from_config(cfg).dataset_label == f"team/otro-dataset@{'b' * 12}"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("DIFFUSION_DATASET_REVISION", "main"),
        ("DIFFUSION_DATASET_REVISION", "41372f5"),
        ("DIFFUSION_DATASET_REVISION", "G" * 40),
        ("DIFFUSION_DATASET_REVISION", "A" * 40),
        ("DIFFUSION_DATASET_REPO", "sin-barra"),
        ("DIFFUSION_DATASET_REPO", "a/b/c"),
        ("DIFFUSION_DATASET_REPO", "../etc/passwd"),
    ],
)
def test_config_rejects_invalid_diffusion_dataset_settings(name: str, value: str) -> None:
    with pytest.raises(ConfigError, match=name):
        WebAppConfig.from_env({name: value})


def test_config_validates_manual_diffusion_revision() -> None:
    with pytest.raises(ConfigError, match="DIFFUSION_DATASET_REVISION"):
        WebAppConfig(diffusion_dataset_revision="main")


def test_config_repr_shows_dataset_but_no_secrets() -> None:
    cfg = WebAppConfig.from_env(
        {
            "HF_TOKEN": FAKE_TOKEN,
            "FOUNDRY_ENDPOINT": "https://x.invalid/openai/v1",
            "FOUNDRY_API_KEY": "k-secret",
            "FOUNDRY_DEPLOYMENT": "gpt-5-mini",
            "AZURE_CLIENT_ID": "11111111-2222-3333-4444-555555555555",
        }
    )
    text = repr(cfg)
    assert "diffusion_dataset_revision='41372f5737d9edda4ee48d201c9576d559499adb'" in text
    assert "prxhh/invoice-agent-diffusion-v1" in text
    for secret in (FAKE_TOKEN, "k-secret", "11111111-2222"):
        assert secret not in text


# --- Catalogo curado ------------------------------------------------------------------------


def test_curated_catalog_covers_countries_degradations_and_writers() -> None:
    assert 6 <= len(INVOICE_SAMPLES) <= 8
    assert {s.country for s in INVOICE_SAMPLES} == {"PE", "CO", "ES", "MX"}
    assert {s.degradation for s in INVOICE_SAMPLES} == {"clean", "scan", "photo", "fax"}
    assert len({s.writer for s in INVOICE_SAMPLES}) >= 4
    assert all(s.writer != 85 for s in INVOICE_SAMPLES)
    assert len({s.invoice_id for s in INVOICE_SAMPLES}) == len(INVOICE_SAMPLES)
    for sample in INVOICE_SAMPLES:
        assert sample.path == f"data/test/shard-09/invoices/{sample.invoice_id}.jpg"
        assert sample.fiscal_profile == ("PE" if sample.country == "PE" else "GEN")
        assert sample.invoice_id in sample.label
        assert " · " in sample.label


def test_catalog_choices_and_line_samples_reference_curated_invoices() -> None:
    ids = {s.invoice_id for s in INVOICE_SAMPLES}
    assert [value for _, value in invoice_sample_choices()] == [
        s.invoice_id for s in INVOICE_SAMPLES
    ]
    assert len(LINE_SAMPLES) == 4
    assert all(s.invoice_id in ids for s in LINE_SAMPLES)
    assert [value for _, value in line_sample_choices()] == [s.key for s in LINE_SAMPLES]
    assert get_invoice_sample("S09_INV_00010").label == "Perú · Limpia (S09_INV_00010)"
    with pytest.raises(SampleError):
        get_invoice_sample("../../etc/passwd")


# --- Carga perezosa con hf_hub_download mockeado -------------------------------------------


def test_load_invoice_returns_image_and_ground_truth(repo: SampleRepository, hub: FakeHub) -> None:
    assert hub.calls == []  # el constructor no descarga nada
    image, meta = repo.load_invoice("S09_INV_00010")

    assert isinstance(image, Image.Image)
    assert image.mode == "RGB"
    assert image.size == (400, 320)
    assert meta["invoice_number"] == "F001-99869"
    assert meta["issue_date"] == "2025-02-16"
    assert meta["total"] == pytest.approx(4571.67)
    assert meta["country"] == "PE"
    assert meta["currency"] == "PEN"
    assert meta["degradation"] == "clean"
    assert meta["template"] == "layout-0"
    assert meta["fiscal_profile"] == "PE"
    assert meta["dataset"] == f"prxhh/invoice-agent-diffusion-v1@{'41372f5737d9'}"

    filenames = [c["filename"] for c in hub.calls]
    assert filenames == [EXPECTED_FILE, "data/test/shard-09/invoices/S09_INV_00010.jpg"]
    for call in hub.calls:
        assert call["repo_id"] == "prxhh/invoice-agent-diffusion-v1"
        assert call["repo_type"] == "dataset"
        assert call["revision"] == DEFAULT_DIFFUSION_DATASET_REVISION
        assert call["token"] == FAKE_TOKEN


def test_expected_json_is_downloaded_once_and_only_curated_records_kept(
    repo: SampleRepository, hub: FakeHub
) -> None:
    repo.load_invoice("S09_INV_00010")
    _, meta = repo.load_invoice("S09_INV_00007")
    assert [c["filename"] for c in hub.calls].count(EXPECTED_FILE) == 1
    assert "S09_INV_99999" not in repo.expected_records()
    assert meta["country"] == "CO"
    assert meta["fiscal_profile"] == "GEN"


def test_load_line_crops_bbox_and_returns_reference(repo: SampleRepository) -> None:
    crop, reference = repo.load_line("pe-number")
    assert reference == "F001-99869"
    # bbox [100, 40, 260, 80] + 6 px de margen por lado.
    assert crop.size == (172, 52)
    with pytest.raises(SampleError, match="línea manuscrita"):
        repo.load_line("no-existe")


def test_missing_hf_token_is_a_clear_error_without_download(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "   ")
    repo = SampleRepository(
        DEFAULT_DIFFUSION_DATASET_REPO, DEFAULT_DIFFUSION_DATASET_REVISION, downloader=hub
    )
    with pytest.raises(SampleError, match="HF_TOKEN") as info:
        repo.load_invoice("S09_INV_00010")
    assert "Factura ficticia (offline)" in str(info.value)
    assert hub.calls == []


@pytest.mark.parametrize(
    "error",
    [ConnectionError("no route to host"), OSError("offline"), RuntimeError("401 Unauthorized")],
)
def test_download_failures_are_friendly_and_never_leak_the_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    monkeypatch.setenv("HF_TOKEN", FAKE_TOKEN)
    hub = FakeHub(tmp_path, error=error)
    repo = SampleRepository(
        DEFAULT_DIFFUSION_DATASET_REPO, DEFAULT_DIFFUSION_DATASET_REVISION, downloader=hub
    )
    with caplog.at_level(logging.DEBUG), pytest.raises(SampleError) as info:
        repo.load_invoice("S09_INV_00010")
    assert str(info.value) == DOWNLOAD_ERROR_MESSAGE
    assert FAKE_TOKEN not in str(info.value)
    assert FAKE_TOKEN not in caplog.text
    # Un fallo no deja cache corrupta: se reintenta en la siguiente pulsacion.
    hub.error = None
    _, meta = repo.load_invoice("S09_INV_00010")
    assert meta["invoice_number"] == "F001-99869"


def test_corrupt_expected_json_or_image_is_a_friendly_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", FAKE_TOKEN)

    def broken(**kwargs: Any) -> str:
        path = tmp_path / Path(kwargs["filename"]).name
        path.write_bytes(b"{ no es json" if path.suffix == ".json" else b"no es jpeg")
        return str(path)

    repo = SampleRepository("a/b", DEFAULT_DIFFUSION_DATASET_REVISION, downloader=broken)
    with pytest.raises(SampleError, match="no es válida"):
        repo.load_invoice("S09_INV_00010")


def test_default_downloader_delegates_to_hf_hub_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_download(**kwargs: Any) -> str:
        seen.update(kwargs)
        return "/tmp/hf_cache/x"  # noqa: S108 (ruta ficticia, no se usa)

    fake_module = types.ModuleType("huggingface_hub")
    fake_module.hf_hub_download = fake_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_module)
    assert _default_downloader(repo_id="a/b", repo_type="dataset") == "/tmp/hf_cache/x"  # noqa: S108
    assert seen == {"repo_id": "a/b", "repo_type": "dataset"}


# --- Render HTML seguro ---------------------------------------------------------------------


MALICIOUS = '<script>alert("xss")</script><img src=x onerror=alert(1)>'


def _invoice(**extra: Any) -> dict[str, Any]:
    base = {
        "invoice_number": "F001-99869",
        "issue_date": "2025-02-16",
        "total": 4571.67,
        "currency": "PEN",
        "extraction": {"needs_review": False},
    }
    base.update(extra)
    return base


VALID = {"valid": True, "needs_review": False}
EXPECTED = {"invoice_number": "F001-99869", "issue_date": "2025-02-16", "total": 4571.67}


def test_kpi_cards_escape_malicious_document_text() -> None:
    html_out = render_kpi_cards(
        _invoice(invoice_number=MALICIOUS, currency=MALICIOUS), VALID, EXPECTED
    )
    assert "<script" not in html_out
    assert "<img" not in html_out
    assert "&lt;script&gt;" in html_out
    assert "onerror=alert(1)&gt;" in html_out


def test_expected_card_and_status_bar_escape_text() -> None:
    card = render_expected_card({"invoice_id": MALICIOUS, "invoice_number": MALICIOUS})
    assert "<script" not in card and "&lt;script&gt;" in card
    bar = render_status_bar(WebAppConfig.from_env({}), dataset_label=MALICIOUS)
    assert "<script" not in bar and "&lt;script&gt;" in bar
    assert "TrOCR-E02" in bar and "Respaldo determinista" in bar and "solo-local" in bar


def test_kpi_cards_show_match_against_ground_truth() -> None:
    ok = render_kpi_cards(_invoice(invoice_number=" f001-99869 "), VALID, EXPECTED)
    assert ok.count("✅ coincide con el dataset") == 3
    assert "Coincidencias con el dataset: 3/3" in ok
    assert "✅ Auto-aceptada" in ok

    bad = render_kpi_cards(
        _invoice(total=4571.0, issue_date="2025-02-17", extraction={"needs_review": True}),
        VALID,
        EXPECTED,
    )
    assert bad.count("✅ coincide con el dataset") == 1
    assert "⚠️ esperado: 2025-02-16" in bad
    assert "⚠️ esperado: 4,571.67" in bad
    assert "⚠️ Revisión humana" in bad
    assert "1/3" in bad


def test_kpi_cards_without_ground_truth_or_before_processing() -> None:
    plain = render_kpi_cards(_invoice(), VALID)
    assert "coincide" not in plain and "esperado" not in plain
    assert "4,571.67 PEN" in plain
    pending = render_kpi_cards(None, None)
    assert "Pendiente" in pending and "—" in pending


def test_compare_with_expected_and_auto_accept_rules() -> None:
    assert compare_with_expected(_invoice(), None) == {}
    assert compare_with_expected(_invoice(total="4571.675"), EXPECTED) == {
        "invoice_number": True,
        "issue_date": True,
        "total": True,
    }
    assert compare_with_expected({}, EXPECTED) == {
        "invoice_number": False,
        "issue_date": False,
        "total": False,
    }
    assert compare_with_expected(_invoice(total=True), {"total": 1.0}) == {"total": False}
    assert is_auto_accepted(_invoice(), VALID) is True
    assert is_auto_accepted(_invoice(), {"valid": False, "needs_review": False}) is False
    assert is_auto_accepted(_invoice(), {"valid": True, "needs_review": True}) is False
    assert is_auto_accepted(None, VALID) is False


def test_region_legend_uses_the_annotation_colors() -> None:
    legend = region_legend_html()
    for label in ("RapidOCR", "TrOCR-E01", "TrOCR-E02", "TrOCR-E00"):
        assert label in legend
    for color in REGION_COLORS.values():
        assert "#{:02x}{:02x}{:02x}".format(*color) in legend
