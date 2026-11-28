"""Pruebas offline de la app web (`invoice_agent.web`): sin red, sin GPU, sin Azure.

Los motores OCR/HTR, el LLM y el cliente de Blob se sustituyen por dobles; ningun test
descarga modelos ni abre sockets salientes.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
import types
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from invoice_agent.agent.engines import Recognition, TextRegion
from invoice_agent.agent.llm import LLMResponse, ToolCall
from invoice_agent.evaluation.metrics import cer, wer
from invoice_agent.web import WebAppConfig, create_asgi_app
from invoice_agent.web import __main__ as web_main
from invoice_agent.web.annotations import (
    BLOB_PREFIX,
    AnnotationError,
    AnnotationStore,
)
from invoice_agent.web.app import (
    MAX_DOCUMENT_SIDE,
    MAX_UPLOAD_BYTES,
    REGION_COLORS,
    EngineRegistry,
    UserFacingError,
    WebApp,
    _default_trocr_factory,
    _ui_call,
    draw_regions,
    make_fictitious_invoice,
    regions_from_trace,
)
from invoice_agent.web.config import (
    DEFAULT_E00_MODEL_ID,
    DEFAULT_E01_REVISION,
    DEFAULT_E02_HUB_REPO,
    DEFAULT_E02_REVISION,
    DEFAULT_HF_HUB_REPO,
    ConfigError,
)
from invoice_agent.web.samples import SampleError, SampleRepository

SHA_A = "a" * 40
FIXED_NOW = datetime(2026, 11, 27, 15, 30, tzinfo=UTC)


# --- Dobles ---------------------------------------------------------------------------------


class FakeOCR:
    """OCR con regiones fijas (texto de la factura ficticia)."""

    def __init__(self, regions: Sequence[TextRegion] | None = None) -> None:
        self.regions = list(
            regions
            if regions is not None
            else [
                TextRegion("r000", (40, 30, 600, 80), "FACTURA (FICTICIA - DEMO)", 0.98, "fake"),
                TextRegion("r001", (40, 200, 200, 230), "Factura Nro.:", 0.97, "fake"),
                TextRegion("r002", (210, 190, 420, 235), "F00l-0OO123", 0.41, "fake"),
                TextRegion("r003", (520, 200, 750, 230), "Fecha de emisión:", 0.95, "fake"),
                TextRegion("r004", (760, 190, 960, 235), "20/11/2026", 0.90, "fake"),
                TextRegion("r005", (520, 670, 740, 700), "Importe total:", 0.96, "fake"),
                TextRegion("r006", (760, 660, 900, 705), "87.20", 0.88, "fake"),
            ]
        )
        self.calls = 0

    def detect_and_recognize(self, image: Any) -> list[TextRegion]:
        self.calls += 1
        return list(self.regions)

    def recognize(self, image: Any) -> Recognition:
        return Recognition("", 0.0, "fake-ocr", 1.0)


class FakeHTR:
    trust_remote_code = False

    def __init__(self, text: str = "F001-000123", engine: str = "fake-e01") -> None:
        self.text = text
        self.engine = engine
        self.calls = 0

    def recognize(self, image: Any) -> Recognition:
        self.calls += 1
        return Recognition(self.text, 0.91, self.engine, 12.5)

    def detect_and_recognize(self, image: Any) -> list[TextRegion]:
        rec = self.recognize(image)
        return [TextRegion("r000", (0, 0, 10, 10), rec.text, rec.confidence, rec.engine)]


class FakeLLM:
    """Pide relectura E01 de la region dudosa y luego valida una factura completa."""

    def __init__(self, invoice_number: str = "F001-000123") -> None:
        self.turns = 0
        self.invoice_number = invoice_number
        self.last_user_content: Any = None

    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Any = None) -> LLMResponse:
        self.turns += 1
        self.last_user_content = messages[1]["content"]
        content = self.last_user_content
        text = content if isinstance(content, str) else content[0]["text"]
        doc_id = json.loads(text)["document_id"]
        if self.turns == 1:
            return LLMResponse(
                tool_calls=(ToolCall("c1", "read_handwritten", {"region_ids": ["r002"]}),)
            )
        invoice = {
            "document_id": doc_id,
            "document_type": "invoice",
            "language": "es",
            "invoice_number": self.invoice_number,
            "issue_date": "2026-11-20",
            "currency": "PEN",
            "subtotal": 73.9,
            "tax_total": 13.3,
            "total": 87.2,
            "extraction": {"engine": "fake+llm", "confidence": 0.9, "needs_review": False},
        }
        return LLMResponse(tool_calls=(ToolCall("c2", "validate_invoice", {"invoice": invoice}),))


class Factories:
    """Factorias contadoras para verificar la carga perezosa."""

    def __init__(self, *, llm: Any = None, llm_error: Exception | None = None) -> None:
        self.counts = {"ocr": 0, "e01": 0, "e02": 0, "e00": 0, "llm": 0}
        self.ocr_engine = FakeOCR()
        self.e01_engine = FakeHTR("hola mundo", "fake-e01")
        self.e02_engine = FakeHTR("hola mundo!", "fake-e02")
        self.e00_engine = FakeHTR("hola mundo cruel", "fake-e00")
        self.llm = llm
        self.llm_error = llm_error

    def ocr(self, config: WebAppConfig) -> Any:
        self.counts["ocr"] += 1
        return self.ocr_engine

    def trocr(self, model_id: str, revision: str | None) -> Any:
        if model_id == DEFAULT_E00_MODEL_ID:
            self.counts["e00"] += 1
            return self.e00_engine
        if model_id == DEFAULT_E02_HUB_REPO:
            self.counts["e02"] += 1
            assert revision == DEFAULT_E02_REVISION
            return self.e02_engine
        self.counts["e01"] += 1
        assert revision == DEFAULT_E01_REVISION
        return self.e01_engine

    def make_llm(self, config: WebAppConfig) -> Any:
        self.counts["llm"] += 1
        if self.llm_error is not None:
            raise self.llm_error
        return self.llm

    def registry(self, config: WebAppConfig) -> EngineRegistry:
        return EngineRegistry(
            config, ocr_factory=self.ocr, trocr_factory=self.trocr, llm_factory=self.make_llm
        )


class FakeContainerClient:
    def __init__(self, error: Exception | None = None) -> None:
        self.uploads: list[dict[str, Any]] = []
        self.error = error

    def upload_blob(self, name: str, data: bytes, **kwargs: Any) -> None:
        if self.error is not None:
            raise self.error
        self.uploads.append({"name": name, "data": data, **kwargs})


class FakeBlobServiceClient:
    def __init__(self, error: Exception | None = None) -> None:
        self.container = FakeContainerClient(error)
        self.requested: list[str] = []

    def get_container_client(self, name: str) -> FakeContainerClient:
        self.requested.append(name)
        return self.container


def _config(**overrides: Any) -> WebAppConfig:
    return WebAppConfig.from_env({k: str(v) for k, v in overrides.items()})


def _webapp(factories: Factories, store: AnnotationStore | None = None, **env: Any) -> WebApp:
    config = _config(**env)
    return WebApp(config, registry=factories.registry(config), annotation_store=store)


def _store(**kwargs: Any) -> AnnotationStore:
    counter = iter(range(1, 1000))
    return AnnotationStore(
        clock=lambda: FIXED_NOW,
        id_factory=lambda: f"{next(counter):08d}" + "f" * 24,
        **kwargs,
    )


def _invoice(**extra: Any) -> dict[str, Any]:
    base = {
        "document_id": "web-abc123",
        "document_type": "invoice",
        "invoice_number": "F00l-0OO123",
        "issue_date": "2026-11-20",
        "total": 87.0,
        "extraction": {"engine": "fake+policy", "confidence": 0.7, "needs_review": True},
    }
    base.update(extra)
    return base


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in (
        "FOUNDRY_ENDPOINT",
        "FOUNDRY_API_KEY",
        "FOUNDRY_DEPLOYMENT",
        "AZURE_STORAGE_ACCOUNT_NAME",
        "AZURE_STORAGE_CONTAINER_ANNOTATIONS",
        "AZURE_CLIENT_ID",
        "WEB_PORT",
        "POLICY_THRESHOLD",
        "E01_REVISION",
        "E00_REVISION",
        "HF_HUB_REPO",
        "E00_MODEL_ID",
        "E02_HUB_REPO",
        "E02_REVISION",
        "DEFAULT_HTR_MODEL",
        "LLM_VISION",
        "HF_TOKEN",
        "DIFFUSION_DATASET_REPO",
        "DIFFUSION_DATASET_REVISION",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "gradio"))


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    # Solo se permite loopback: asyncio en Windows crea su self-pipe con un socketpair local.
    loopback = {"127.0.0.1", "::1", "localhost"}
    original_connect = socket.socket.connect

    def _guarded_connect(self: socket.socket, address: Any) -> Any:
        host = address[0] if isinstance(address, tuple) else address
        if host not in loopback:
            raise AssertionError(f"acceso a red prohibido en pruebas unitarias: {host!r}")
        return original_connect(self, address)

    def _blocked(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("acceso a red prohibido en pruebas unitarias")

    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket, "create_connection", _blocked)


# --- WebAppConfig ---------------------------------------------------------------------------


def test_config_defaults() -> None:
    cfg = WebAppConfig.from_env({})
    assert cfg.port == 7860
    assert cfg.policy_threshold == 0.75
    assert cfg.hf_hub_repo == DEFAULT_HF_HUB_REPO == "prxhh/invoice-agent-trocr-catmus-es"
    assert cfg.e01_revision == DEFAULT_E01_REVISION
    assert cfg.e00_model_id == "microsoft/trocr-base-handwritten"
    assert cfg.e00_revision is None
    assert cfg.e02_hub_repo == DEFAULT_E02_HUB_REPO == "prxhh/invoice-agent-trocr-e02-invoices-es"
    assert cfg.e02_revision == DEFAULT_E02_REVISION == "b41fe56d01558c5d4c087d76dce76c5e902dd9d4"
    assert cfg.default_htr_model == "e02"
    assert cfg.storage_enabled is False
    assert cfg.foundry_configured is False
    assert "Respaldo determinista" in cfg.llm_mode_label
    assert "solo-local" in cfg.storage_mode_label


def test_config_reads_overrides() -> None:
    cfg = _config(
        WEB_PORT=8080,
        POLICY_THRESHOLD="0.5",
        E01_REVISION=SHA_A,
        E00_REVISION="b" * 40,
        HF_HUB_REPO="org/otro-modelo",
        AZURE_STORAGE_ACCOUNT_NAME="stinvoiceagentdev",
        AZURE_STORAGE_CONTAINER_ANNOTATIONS="annotations",
    )
    assert (cfg.port, cfg.policy_threshold) == (8080, 0.5)
    assert cfg.e01_revision == SHA_A
    assert cfg.e00_revision == "b" * 40
    assert cfg.hf_hub_repo == "org/otro-modelo"
    assert cfg.storage_enabled is True


def test_config_reads_e02_overrides_pinned_by_sha() -> None:
    cfg = _config(E02_HUB_REPO="org/e02-alt", E02_REVISION="c" * 40, DEFAULT_HTR_MODEL="E01")
    assert (cfg.e02_hub_repo, cfg.e02_revision) == ("org/e02-alt", "c" * 40)
    assert cfg.default_htr_model == "e01"
    assert "c" * 40 in repr(cfg)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("E02_REVISION", "main"),
        ("E02_REVISION", "B" * 40),
        ("E02_HUB_REPO", "sin-barra"),
        ("DEFAULT_HTR_MODEL", "e00"),
        ("DEFAULT_HTR_MODEL", "e03"),
    ],
)
def test_config_rejects_invalid_e02_settings(name: str, value: str) -> None:
    with pytest.raises(ConfigError, match=name):
        WebAppConfig.from_env({name: value})


@pytest.mark.parametrize("port", ["0", "65536", "-1", "abc", "80.5"])
def test_config_rejects_invalid_port(port: str) -> None:
    with pytest.raises(ConfigError, match="WEB_PORT"):
        WebAppConfig.from_env({"WEB_PORT": port})


@pytest.mark.parametrize("port", ["1", "65535"])
def test_config_accepts_port_limits(port: str) -> None:
    assert WebAppConfig.from_env({"WEB_PORT": port}).port == int(port)


@pytest.mark.parametrize("value", ["-0.01", "1.01", "nan", "inf", "alto"])
def test_config_rejects_invalid_threshold(value: str) -> None:
    with pytest.raises(ConfigError, match="POLICY_THRESHOLD"):
        WebAppConfig.from_env({"POLICY_THRESHOLD": value})


@pytest.mark.parametrize("value", ["0", "1", "0.0", "1.0"])
def test_config_accepts_threshold_limits(value: str) -> None:
    assert WebAppConfig.from_env({"POLICY_THRESHOLD": value}).policy_threshold == float(value)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("E01_REVISION", "abc123"),
        ("E01_REVISION", "A" * 40),
        ("E01_REVISION", "g" * 40),
        ("E01_REVISION", "a" * 41),
        ("E00_REVISION", "main"),
        ("E00_REVISION", "a" * 39),
    ],
)
def test_config_rejects_non_sha40_revisions(name: str, value: str) -> None:
    with pytest.raises(ConfigError, match=name):
        WebAppConfig.from_env({name: value})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("HF_HUB_REPO", "sin-barra"),
        ("E00_MODEL_ID", "../../etc/passwd"),
        ("AZURE_STORAGE_ACCOUNT_NAME", "Cuenta_Invalida"),
        ("AZURE_STORAGE_CONTAINER_ANNOTATIONS", "Bad--Name"),
    ],
)
def test_config_rejects_invalid_identifiers(name: str, value: str) -> None:
    with pytest.raises(ConfigError):
        WebAppConfig.from_env({name: value})


def test_config_repr_never_exposes_secrets() -> None:
    client_id = "12345678-90ab-cdef-1234-567890abcdef"
    env = {
        "FOUNDRY_ENDPOINT": "https://example-foundry.invalid/openai/v1",
        "FOUNDRY_API_KEY": "fake-api-key-should-not-leak",
        "FOUNDRY_DEPLOYMENT": "gpt-5-mini",
        "HF_TOKEN": "hf_fake_token_should_not_leak",
        "AZURE_CLIENT_ID": client_id,
    }
    cfg = WebAppConfig.from_env(env)
    assert cfg.foundry_configured is True
    assert cfg.azure_client_id == client_id
    for text in (repr(cfg), str(cfg), cfg.llm_mode_label, cfg.storage_mode_label):
        assert "fake-api-key-should-not-leak" not in text
        assert "hf_fake_token_should_not_leak" not in text
        assert client_id not in text
        assert "example-foundry" not in text
    assert "azure_client_id='<set>'" in repr(cfg)
    assert "gpt-5-mini" in cfg.llm_mode_label


@pytest.mark.parametrize(
    ("raw", "expected"), [("", True), ("true", True), ("1", True), ("false", False), ("no", False)]
)
def test_config_llm_vision_flag(raw: str, expected: bool) -> None:
    assert WebAppConfig.from_env({"LLM_VISION": raw}).llm_vision is expected


def test_config_rejects_invalid_llm_vision() -> None:
    with pytest.raises(ConfigError, match="LLM_VISION"):
        WebAppConfig.from_env({"LLM_VISION": "quizas"})


def test_config_requires_all_foundry_vars() -> None:
    cfg = WebAppConfig.from_env({"FOUNDRY_ENDPOINT": "https://x.invalid", "FOUNDRY_API_KEY": "k"})
    assert cfg.foundry_configured is False
    assert cfg.foundry_deployment is None


# --- FastAPI / healthz / carga perezosa -----------------------------------------------------


def test_healthz_ok_without_instantiating_engines(no_network: None) -> None:
    from fastapi.testclient import TestClient

    def explode(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ningun motor debe crearse para /healthz")

    config = WebAppConfig.from_env({})
    registry = EngineRegistry(
        config, ocr_factory=explode, trocr_factory=explode, llm_factory=explode
    )
    webapp = WebApp(config, registry=registry)
    client = TestClient(create_asgi_app(webapp=webapp))

    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    # Gradio sigue montado en `/` sin cargar motores.
    assert client.get("/").status_code == 200
    assert registry.status() == {
        "ocr": False,
        "e01": False,
        "e02": False,
        "e00": False,
        "llm": False,
    }


def test_tab1_loads_only_the_chosen_htr_and_tab2_loads_e00_e01_e02() -> None:
    factories = Factories()
    webapp = _webapp(factories)

    webapp.process_document(make_fictitious_invoice())
    assert factories.counts == {"ocr": 1, "e01": 0, "e02": 1, "e00": 0, "llm": 1}
    assert webapp.registry.status()["e00"] is False
    assert webapp.registry.status()["e01"] is False

    webapp.process_document(make_fictitious_invoice())
    assert factories.counts["ocr"] == 1, "los motores se crean una sola vez"
    assert factories.counts["e02"] == 1

    webapp.compare_htr(Image.new("RGB", (200, 40), "white"), "hola mundo")
    assert factories.counts == {"ocr": 1, "e01": 1, "e02": 1, "e00": 1, "llm": 1}


def test_tab1_can_use_e01_instead_of_the_default_e02() -> None:
    factories = Factories()
    factories.e01_engine = FakeHTR("F001-000123", "fake-e01")
    webapp = _webapp(factories)

    res = webapp.process_document(make_fictitious_invoice(), None, "E01")

    assert factories.counts == {"ocr": 1, "e01": 1, "e02": 0, "e00": 0, "llm": 1}
    assert {row[0]: row[1] for row in res.region_rows}["r002"] == "e01"
    assert "TrOCR-E01" in res.summary_md
    with pytest.raises(UserFacingError, match="Modelo HTR"):
        webapp.process_document(make_fictitious_invoice(), None, "e00")


def test_tab1_default_htr_model_is_configurable() -> None:
    factories = Factories()
    webapp = _webapp(factories, DEFAULT_HTR_MODEL="e01")
    res = webapp.process_document(make_fictitious_invoice())
    assert factories.counts["e01"] == 1 and factories.counts["e02"] == 0
    assert "TrOCR-E01" in res.summary_md


def test_tab2_alone_never_loads_ocr_or_llm() -> None:
    factories = Factories()
    webapp = _webapp(factories)
    webapp.compare_htr(Image.new("RGB", (200, 40), "white"))
    assert factories.counts == {"ocr": 0, "e01": 1, "e02": 1, "e00": 1, "llm": 0}


def test_tab2_loads_each_model_only_when_it_is_used() -> None:
    order: list[str] = []

    class Tracking(FakeHTR):
        def recognize(self, image: Any) -> Recognition:
            order.append(f"use:{self.engine}")
            return super().recognize(image)

    def trocr(model_id: str, revision: str | None) -> FakeHTR:
        name = {DEFAULT_E00_MODEL_ID: "e00", DEFAULT_E02_HUB_REPO: "e02"}.get(model_id, "e01")
        order.append(f"load:{name}")
        return Tracking("x", name)

    registry = EngineRegistry(WebAppConfig.from_env({}), trocr_factory=trocr)
    WebApp(registry.config, registry=registry).compare_htr(Image.new("RGB", (200, 40), "white"))
    assert order == ["load:e00", "use:e00", "load:e01", "use:e01", "load:e02", "use:e02"]


def test_engine_registry_is_thread_safe() -> None:
    created: list[int] = []

    def slow_trocr(model_id: str, revision: str | None) -> FakeHTR:
        created.append(1)
        time.sleep(0.05)
        return FakeHTR()

    registry = EngineRegistry(WebAppConfig.from_env({}), trocr_factory=slow_trocr)
    results: list[Any] = []
    threads = [threading.Thread(target=lambda: results.append(registry.e01())) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(created) == 1
    assert len({id(r) for r in results}) == 1


def test_engine_registry_caps_loaded_htr_models_to_two() -> None:
    factories = Factories()
    webapp = _webapp(factories)

    webapp.compare_htr(Image.new("RGB", (200, 40), "white"))
    status_after_tab2 = webapp.registry.status()
    loaded = [name for name in ("e00", "e01", "e02") if status_after_tab2[name]]
    assert len(loaded) == 2
    assert status_after_tab2 == {"ocr": False, "e00": False, "e01": True, "e02": True, "llm": False}

    # Al cargar e00 de nuevo se desaloja e01 y se conserva el modelo por defecto (e02).
    webapp.registry.e00()
    assert webapp.registry.status() == {
        "ocr": False,
        "e00": True,
        "e01": False,
        "e02": True,
        "llm": False,
    }


def test_registry_rejects_trocr_with_remote_code() -> None:
    class Unsafe(FakeHTR):
        trust_remote_code = True

    registry = EngineRegistry(WebAppConfig.from_env({}), trocr_factory=lambda m, r: Unsafe())
    with pytest.raises(RuntimeError, match="trust_remote_code=False"):
        registry.e01()
    with pytest.raises(RuntimeError, match="trust_remote_code=False"):
        registry.e00()
    with pytest.raises(RuntimeError, match="trust_remote_code=False"):
        registry.e02()


def test_default_trocr_factory_pins_revision_and_disables_remote_code() -> None:
    # Construir TrOCREngine no descarga nada: los pesos se cargan al primer recognize().
    e01 = _default_trocr_factory(DEFAULT_HF_HUB_REPO, DEFAULT_E01_REVISION)
    e02 = _default_trocr_factory(DEFAULT_E02_HUB_REPO, DEFAULT_E02_REVISION)
    e00 = _default_trocr_factory(DEFAULT_E00_MODEL_ID, None)
    for engine in (e01, e02, e00):
        assert engine.trust_remote_code is False
        assert engine._model is None
    assert e01.revision == DEFAULT_E01_REVISION
    assert e02.revision == DEFAULT_E02_REVISION == "b41fe56d01558c5d4c087d76dce76c5e902dd9d4"
    assert (e01.num_beams, e01.max_new_tokens) == (4, 128)


# --- Pestana 1 ------------------------------------------------------------------------------


def test_tab1_full_flow_with_fake_llm() -> None:
    llm = FakeLLM()
    factories = Factories(llm=llm)
    factories.e02_engine = FakeHTR("F001-000123")
    webapp = _webapp(factories)

    res = webapp.process_document(make_fictitious_invoice())

    assert llm.turns == 2
    assert res.route == "LLM Foundry con herramientas + visión"
    assert isinstance(llm.last_user_content, list), "por defecto la web envia la imagen"
    assert res.cross_check is not None and res.cross_check["all_supported"] is True
    assert "campos clave respaldados" in res.summary_md
    assert res.fallback_reason is None
    assert res.validation["valid"] is True
    assert res.invoice["invoice_number"] == "F001-000123"
    assert res.invoice["document_id"].startswith("web-")
    assert "source_dataset_id" not in res.invoice
    assert res.invoice["extraction"]["needs_review"] is False
    assert res.review_defaults == {
        "invoice_number": "F001-000123",
        "issue_date": "2026-11-20",
        "total": "87.20",
    }
    by_region = {row[0]: row for row in res.region_rows}
    assert by_region["r002"][1] == "e02"
    assert by_region["r002"][3] == "F001-000123"
    assert "LLM pidió relectura" in by_region["r002"][2]
    assert "**Ruta:** LLM Foundry" in res.summary_md
    assert "Relecturas HTR:** 1" in res.summary_md
    assert "válida" in res.summary_md
    assert res.annotated_image.size == (1100, 860)
    # Traza serializable y sin bytes de imagen.
    serialized = json.dumps(res.trace, ensure_ascii=False)
    assert "bytes:" not in serialized


def test_tab1_text_only_mode_and_cross_check_flags_unsupported_number() -> None:
    llm = FakeLLM(invoice_number="F001-000128")
    factories = Factories(llm=llm)
    factories.e02_engine = FakeHTR("F001-000123")
    webapp = _webapp(factories, LLM_VISION="false")

    res = webapp.process_document(make_fictitious_invoice())

    assert res.route == "LLM Foundry con herramientas"
    assert isinstance(llm.last_user_content, str)
    assert res.validation["valid"] is True
    assert res.invoice["extraction"]["needs_review"] is True
    assert res.cross_check["unsupported"] == ["invoice_number"]
    assert "sin respaldo OCR/TrOCR: `invoice_number`" in res.summary_md
    # Reintento por recorte (solo HTR en modo texto): no hay respaldo y se mantiene la revision.
    assert res.cross_check.get("after_crop_retry") == 1, "se muestra la verificacion vigente"
    retry = next(step for step in res.trace if step["action"] == "crop_retry")
    assert retry["llm_used"] is False and retry["applied"] == {}
    assert "reintento por recorte (1 recorte(s); corregido: ninguno)" in res.summary_md
    assert llm.turns == 2, "sin vision no hay llamada extra al LLM"


@pytest.mark.parametrize(
    ("profile", "valid"), [(None, True), ("GEN", True), ("pe", True), ("AR", False)]
)
def test_tab1_fiscal_profile_selector(profile: str | None, valid: bool) -> None:
    factories = Factories(llm=FakeLLM())
    factories.e02_engine = FakeHTR("F001-000123")
    webapp = _webapp(factories)

    res = webapp.process_document(make_fictitious_invoice(), None, None, profile)

    expected = (profile or "GEN").upper()
    assert res.validation["fiscal_profile"] == expected
    assert f"**Perfil fiscal:** {expected}" in res.summary_md
    tool_results = [s["result"] for s in res.trace if s["action"] == "tool:validate_invoice"]
    assert tool_results and all(r["fiscal_profile"] == expected for r in tool_results)
    if valid:
        assert res.validation["valid"] is True
        assert res.route.startswith("LLM Foundry")
    else:
        # La factura del LLM en PEN no cumple el perfil AR (ARS/USD): la herramienta se lo
        # dice, falla el reintento y la factura termina en el respaldo con revision humana.
        assert any("currency" in e for e in tool_results[0]["fiscal_errors"])
        assert res.route == "respaldo determinista"
        assert res.invoice["extraction"]["needs_review"] is True


def test_tab1_rejects_unknown_fiscal_profile_before_loading_engines() -> None:
    factories = Factories()
    webapp = _webapp(factories)
    with pytest.raises(UserFacingError, match="Perfil fiscal"):
        webapp.process_document(make_fictitious_invoice(), None, None, "MX")
    assert not any(webapp.registry.status().values())


def test_tab1_warns_about_blurry_photo_without_blocking() -> None:
    from PIL import ImageFilter

    factories = Factories(llm=FakeLLM())
    factories.e02_engine = FakeHTR("F001-000123")
    webapp = _webapp(factories)
    blurry = make_fictitious_invoice().filter(ImageFilter.GaussianBlur(4))

    res = webapp.process_document(blurry)

    assert res.image_quality is not None and res.image_quality["blurry"] is True
    assert len(res.warnings) == 1 and "borrosa" in res.warnings[0]
    assert res.summary_md.startswith("⚠️ **La imagen parece borrosa")
    step = res.trace[0]
    assert step["action"] == "image_quality" and step["blurry"] is True
    assert step["warnings"] == res.warnings
    # No bloquea: el agente procesa la factura igual.
    assert res.invoice["invoice_number"] == "F001-000123"
    assert res.route.startswith("LLM Foundry")


def test_tab1_sharp_fictitious_invoice_has_no_blur_warning() -> None:
    res = _webapp(Factories()).process_document(make_fictitious_invoice())
    assert res.image_quality["blurry"] is False
    assert res.image_quality["sharpness"] > res.image_quality["threshold"]
    assert res.warnings == []
    assert "borrosa" not in res.summary_md
    assert json.dumps(res.trace[0])


def test_tab1_degraded_flow_without_llm_uses_deterministic_fallback() -> None:
    factories = Factories(llm=None)
    factories.e02_engine = FakeHTR("F001-000123")
    webapp = _webapp(factories)

    res = webapp.process_document(make_fictitious_invoice())

    assert res.route == "respaldo determinista"
    assert res.fallback_reason == "llm_client_not_configured"
    assert res.invoice["invoice_number"] == "F001-000123"
    assert res.invoice["issue_date"] == "2026-11-20"
    assert res.invoice["total"] == pytest.approx(87.2)
    assert res.invoice["extraction"]["needs_review"] is True
    motors = {row[0]: row[1] for row in res.region_rows}
    assert motors["r002"] == "e02"
    assert motors["r000"] == "ocr"
    assert "respaldo determinista" in res.summary_md
    assert res.cross_check is None
    assert "no aplica" in res.summary_md
    assert "Respaldo determinista" in webapp.header_markdown()


def test_tab1_llm_init_error_falls_back_and_reports_reason() -> None:
    factories = Factories(llm_error=ValueError("falta FOUNDRY_ENDPOINT"))
    webapp = _webapp(factories)
    res = webapp.process_document(make_fictitious_invoice())
    assert res.route == "respaldo determinista"
    assert res.fallback_reason == "llm_init_error:ValueError"
    assert "falta FOUNDRY" not in res.summary_md


def test_header_shows_mode_revision_and_pii_warning() -> None:
    webapp = _webapp(
        Factories(),
        FOUNDRY_ENDPOINT="https://x.invalid/openai/v1",
        FOUNDRY_API_KEY="k-secret",
        FOUNDRY_DEPLOYMENT="gpt-5-mini",
    )
    header = webapp.header_markdown()
    assert "LLM Foundry + visión" in header
    assert "gpt-5-mini" in header
    assert DEFAULT_E01_REVISION[:12] in header
    assert DEFAULT_E02_REVISION[:12] in header
    assert "HTR por defecto:** TrOCR-E02" in header
    assert "No subas facturas reales" in header
    assert "PII" in header
    assert "k-secret" not in header


def test_pii_warning_discloses_that_image_and_text_are_sent() -> None:
    from invoice_agent.web.app import PII_WARNING_MD

    assert "Azure AI Foundry" in PII_WARNING_MD
    assert "texto reconocido" in PII_WARNING_MD
    assert "imagen de la página" in PII_WARNING_MD
    assert "LLM_VISION=false" in PII_WARNING_MD
    assert "recorte ampliado" in PII_WARNING_MD


def test_draw_regions_colors_boxes_by_engine_without_mutating_input() -> None:
    base = Image.new("RGB", (200, 120), "white")
    regions = [
        {"region_id": "r0", "bbox": [10, 10, 60, 40], "motor": "ocr"},
        {"region_id": "r1", "bbox": [80, 10, 130, 40], "motor": "e01"},
        {"region_id": "r2", "bbox": [140, 70, 190, 110], "motor": "e00"},
        {"region_id": "bad", "bbox": None, "motor": "ocr"},
    ]
    out = draw_regions(base, regions)
    assert out is not base
    assert base.getpixel((10, 25)) == (255, 255, 255)
    assert out.getpixel((10, 25)) == REGION_COLORS["ocr"]
    assert out.getpixel((80, 25)) == REGION_COLORS["e01"]
    assert out.getpixel((140, 90)) == REGION_COLORS["e00"]
    assert REGION_COLORS["e02"] not in (REGION_COLORS["e01"], REGION_COLORS["e00"])
    assert out.getpixel((100, 90)) == (255, 255, 255)


def test_make_fictitious_invoice_is_deterministic_and_not_blank() -> None:
    first = make_fictitious_invoice(seed=7)
    second = make_fictitious_invoice(seed=7)
    assert first.mode == "RGB"
    assert first.size == (1100, 860)
    assert first.tobytes() == second.tobytes()
    # Hay tinta negra (impreso) y azul (campos "manuscritos").
    colors = {c for _, c in first.getcolors(maxcolors=1_000_000)}
    assert any(r < 60 and g < 60 and b < 60 for r, g, b in colors)
    assert any(b > 90 and r < 60 for r, g, b in colors)


@pytest.mark.parametrize("bad", [None, ""])
def test_tab1_empty_input_is_a_friendly_error(bad: Any) -> None:
    webapp = _webapp(Factories())
    with pytest.raises(UserFacingError, match="Sube una imagen"):
        webapp.process_document(None, bad)
    assert webapp.registry.status()["ocr"] is False


@pytest.mark.parametrize(
    ("name", "content", "match"),
    [
        ("corrupta.png", b"\x89PNG\r\n\x1a\nesto no es una imagen", "No se pudo abrir"),
        ("roto.pdf", b"%PDF-1.7\nbasura sin estructura", "No se pudo abrir"),
        ("texto.jpg", b"hola", "No se pudo abrir"),
        ("vacio.png", b"", "vacío"),
    ],
)
def test_tab1_invalid_files_are_friendly_errors(
    tmp_path: Path, name: str, content: bytes, match: str
) -> None:
    path = tmp_path / name
    path.write_bytes(content)
    webapp = _webapp(Factories())
    with pytest.raises(UserFacingError, match=match):
        webapp.process_document(None, str(path))
    assert webapp.registry.status()["ocr"] is False


def test_tab1_rejects_files_over_10mb(tmp_path: Path) -> None:
    path = tmp_path / "grande.png"
    with path.open("wb") as handle:
        handle.truncate(MAX_UPLOAD_BYTES + 1)
    with pytest.raises(UserFacingError, match="10 MB"):
        _webapp(Factories()).process_document(None, str(path))


def test_tab1_accepts_uploaded_file_objects_and_downscales(tmp_path: Path) -> None:
    path = tmp_path / "grande.png"
    Image.new("RGB", (4800, 1200), "white").save(path)
    factories = Factories()
    webapp = _webapp(factories)
    upload = types.SimpleNamespace(path=str(path))
    res = webapp.process_document(None, upload)
    assert max(res.annotated_image.size) == MAX_DOCUMENT_SIDE
    assert res.annotated_image.size == (2400, 600)
    assert factories.ocr_engine.calls == 1


def test_tab1_file_takes_priority_over_viewer_image(tmp_path: Path) -> None:
    path = tmp_path / "doc.png"
    Image.new("RGB", (300, 100), "white").save(path)
    webapp = _webapp(Factories())
    res = webapp.process_document(Image.new("RGB", (50, 50), "white"), {"path": str(path)})
    assert res.annotated_image.size == (300, 100)


def test_tab1_renders_first_page_of_a_real_pdf(tmp_path: Path) -> None:
    pytest.importorskip("pypdfium2")
    path = tmp_path / "factura.pdf"
    make_fictitious_invoice().save(path, format="PDF")
    res = _webapp(Factories()).process_document(None, str(path))
    assert res.annotated_image.width > 0
    assert res.region_rows


def test_regions_from_trace_handles_llm_base_reread_and_malformed_entries() -> None:
    trace = [
        {
            "action": "ocr_document",
            "regions": [
                {"region_id": "r0", "bbox": [0, 0, 10, 10], "text": "Total", "confidence": 0.99},
                {"region_id": "r1", "bbox": [0, 30, 10, 40], "text": "", "confidence": 0.1},
                {"bbox": [0, 0, 1, 1]},
                "basura",
            ],
        },
        {
            "action": "tool:read_handwritten",
            "arguments": {"region_ids": ["r1"], "model": "base"},
            "result": {"ok": True, "results": [{"region_id": "r1", "text": "87.20"}]},
        },
        {"action": "tool:read_handwritten", "result": {"ok": False, "error": "x"}},
    ]
    regions = regions_from_trace(trace, threshold=0.75)
    assert [r["region_id"] for r in regions] == ["r0", "r1"]
    assert regions[0]["motor"] == "ocr"
    assert "OCR aceptado" in regions[0]["motivo"]
    assert regions[1]["motor"] == "e00"
    assert regions[1]["texto"] == "87.20"


def test_regions_from_trace_pairs_fallback_rereads_with_e01_calls() -> None:
    trace = [
        {
            "action": "ocr_document",
            "regions": [
                {"region_id": "a", "bbox": [0, 0, 5, 5], "text": "??", "confidence": 0.2},
                {"region_id": "b", "bbox": [0, 50, 5, 55], "text": "ok", "confidence": 0.95},
            ],
        },
        {"action": "deterministic_fallback", "reread_region_ids": ["a"], "reread_count": 1},
    ]
    calls = [Recognition("F001", 0.8, "e01", 3.0)]
    regions = {r["region_id"]: r for r in regions_from_trace(trace, calls, 0.75)}
    assert regions["a"]["motor"] == "e01"
    assert regions["a"]["texto"] == "F001"
    assert regions["b"]["motor"] == "ocr"
    as_e02 = regions_from_trace(trace, calls, 0.75, primary_label="e02")
    assert {r["region_id"]: r["motor"] for r in as_e02} == {"a": "e02", "b": "ocr"}


def test_ui_call_turns_errors_into_gradio_errors_without_tracebacks() -> None:
    import gradio as gr

    def user_error() -> None:
        raise UserFacingError("Sube una imagen")

    def crash() -> None:
        raise KeyError("detalle-interno-secreto")

    with pytest.raises(gr.Error) as friendly:
        _ui_call(user_error)
    assert "Sube una imagen" in str(friendly.value)

    with pytest.raises(gr.Error) as internal:
        _ui_call(crash)
    message = str(internal.value)
    assert "Error interno" in message
    assert "incidente" in message
    assert "detalle-interno-secreto" not in message
    assert "Traceback" not in message


# --- Pestana 2 ------------------------------------------------------------------------------


def test_tab2_compare_with_reference_reports_exact_cer_wer() -> None:
    rows = _webapp(Factories()).compare_htr(Image.new("RGB", (200, 40), "white"), " hola mundo ")
    by_model = {row[0].split(" ")[0]: row for row in rows}
    assert list(by_model) == ["E00", "E01", "E02"]
    e00, e01, e02 = by_model["E00"], by_model["E01"], by_model["E02"]
    assert e00[1] == "hola mundo cruel"
    assert e01[1] == "hola mundo"
    # E00: inserta " cruel" (6 caracteres sobre 10) y 1 palabra sobre 2.
    assert e00[4] == 0.6 == round(cer("hola mundo", "hola mundo cruel"), 4)
    assert e00[5] == 0.5 == round(wer("hola mundo", "hola mundo cruel"), 4)
    assert (e01[4], e01[5]) == (0.0, 0.0)
    assert e01[2] == 0.91
    assert e01[3] == 12.5
    # E02: "hola mundo!" inserta 1 caracter sobre 10; la palabra "mundo!" difiere.
    assert e02[1] == "hola mundo!"
    assert e02[4] == 0.1 == round(cer("hola mundo", "hola mundo!"), 4)
    assert e02[5] == 0.5 == round(wer("hola mundo", "hola mundo!"), 4)
    assert all(isinstance(row[3], float) for row in rows), "latencia por modelo"


@pytest.mark.parametrize("reference", [None, "", "   "])
def test_tab2_compare_without_reference_omits_cer_wer(reference: str | None) -> None:
    rows = _webapp(Factories()).compare_htr(Image.new("RGB", (200, 40), "white"), reference)
    assert len(rows) == 3
    assert all(row[4] is None and row[5] is None for row in rows)
    assert all(row[1] for row in rows)


def test_tab2_empty_or_corrupt_line_is_a_friendly_error() -> None:
    webapp = _webapp(Factories())
    with pytest.raises(UserFacingError, match="línea"):
        webapp.compare_htr(None, "ref")
    with pytest.raises(UserFacingError, match="No se pudo abrir"):
        webapp.compare_htr(b"no-es-imagen", "ref")
    assert webapp.registry.status()["e00"] is False
    assert webapp.registry.status()["e02"] is False


# --- AnnotationStore ------------------------------------------------------------------------


def test_annotation_applies_corrections_and_revalidates() -> None:
    store = _store()
    record, validation = store.build_record(
        _invoice(),
        invoice_number=" F001-000123 ",
        issue_date="2026-11-20",
        total="S/ 1.234,50",
        note="Corregido el numero leido por OCR",
    )
    invoice = record["invoice"]
    assert invoice["invoice_number"] == "F001-000123"
    assert invoice["total"] == 1234.5
    assert record["corrected_fields"] == ["invoice_number", "total"]
    assert record["original_fields"]["invoice_number"] == "F00l-0OO123"
    assert validation["valid"] is True
    assert validation["needs_review"] is False
    assert invoice["extraction"]["needs_review"] is False
    assert record["note"] == "Corregido el numero leido por OCR"
    assert record["record_type"] == "invoice_correction"
    assert record["created_at"] == "2026-11-27T15:30:00+00:00"


def test_annotation_empty_field_removes_value_and_flags_review() -> None:
    record, validation = _store().build_record(
        _invoice(), invoice_number="", issue_date="2026-11-20", total="87"
    )
    assert "invoice_number" not in record["invoice"]
    assert validation["needs_review"] is True
    assert any("invoice_number" in w for w in validation["warnings"])


def test_annotation_drops_keys_outside_schema() -> None:
    record, _ = _store().build_record(
        _invoice(debug_text="texto interno", regions=[{"x": 1}]),
        invoice_number="F1",
        issue_date="2026-11-20",
        total=1,
    )
    assert "debug_text" not in record["invoice"]
    assert "regions" not in record["invoice"]


@pytest.mark.parametrize(
    "payload",
    [
        {"image": b"\x89PNG"},
        {"vendor": {"name": bytearray(b"x")}},
        {"line_items": [{"description": memoryview(b"x")}]},
        {"preview": "data:image/png;base64,iVBORw0KGgo="},
        {"image": Image.new("RGB", (2, 2))},
    ],
)
def test_annotation_rejects_image_binaries(payload: dict[str, Any]) -> None:
    with pytest.raises(AnnotationError):
        _store().build_record(
            _invoice(**payload), invoice_number="F1", issue_date="2026-11-20", total=1
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"total": "doce"}, "total"),
        ({"total": "nan"}, "total"),
        ({"total": True}, "total"),
        ({"invoice_number": "X" * 65}, "invoice_number"),
        ({"note": "n" * 501}, "nota"),
    ],
)
def test_annotation_rejects_invalid_fields(kwargs: dict[str, Any], match: str) -> None:
    args = {"invoice_number": "F1", "issue_date": "2026-11-20", "total": 1, **kwargs}
    with pytest.raises(AnnotationError, match=match):
        _store().build_record(_invoice(), **args)


def test_annotation_requires_an_invoice() -> None:
    with pytest.raises(AnnotationError, match="procesa un documento"):
        _store().build_record({}, invoice_number="F1")
    with pytest.raises(AnnotationError, match="document_id"):
        _store().build_record({"total": 1.0}, invoice_number="F1")


def test_annotation_save_rejects_schema_invalid_date() -> None:
    with pytest.raises(AnnotationError, match="invoice.json"):
        _store().save(_invoice(), invoice_number="F1", issue_date="2026-13-45", total=1)


def test_annotation_uploads_with_overwrite_false_to_dated_prefix() -> None:
    blob = FakeBlobServiceClient()
    store = _store(
        account_name="stinvoiceagentdev", container="annotations", blob_service_client=blob
    )
    result = store.save(
        _invoice(document_id="web/../abc 123"),
        invoice_number="F001-000123",
        issue_date="2026-11-20",
        total="87.20",
    )
    assert result.saved_remotely is True
    assert blob.requested == ["annotations"]
    (upload,) = blob.container.uploads
    assert upload["overwrite"] is False
    assert upload["name"] == f"{BLOB_PREFIX}/2026-11-27/web-..-abc-123-00000001.json"
    assert upload["name"] == result.blob_name
    assert "/" not in upload["name"].split("/", 2)[2], "document_id no puede crear subrutas"
    body = json.loads(upload["data"].decode("utf-8"))
    assert body == result.record
    assert body["invoice"]["total"] == 87.2
    assert "annotations/web-feedback/2026-11-27/" in result.message


def test_annotation_upload_failure_returns_local_record_without_raising() -> None:
    blob = FakeBlobServiceClient(error=PermissionError("403 AuthorizationPermissionMismatch"))
    store = _store(account_name="stacct001", container="annotations", blob_service_client=blob)
    result = store.save(_invoice(), invoice_number="F1", issue_date="2026-11-20", total=1)
    assert result.saved_remotely is False
    assert result.blob_name is None
    assert "PermissionError" in result.message
    assert result.record["invoice"]["invoice_number"] == "F1"


def test_annotation_degraded_mode_without_storage() -> None:
    store = AnnotationStore.from_config(WebAppConfig.from_env({}))
    assert store.remote_enabled is False
    result = store.save(_invoice(), invoice_number="F1", issue_date="2026-11-20", total=1)
    assert result.saved_remotely is False
    assert "solo-local" in result.message
    assert json.loads(result.to_json()) == result.record


def test_annotation_uses_managed_identity_and_never_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    created: dict[str, Any] = {}

    class FakeMI:
        def __init__(self, *, client_id: str | None = None) -> None:
            created["mi_client_id"] = client_id

    class FakeDefault:
        def __init__(self, **kwargs: Any) -> None:
            created["default"] = kwargs

    class FakeBSC(FakeBlobServiceClient):
        def __init__(self, *, account_url: str, credential: Any) -> None:
            super().__init__()
            created["account_url"] = account_url
            created["credential"] = type(credential).__name__
            created["client"] = self

    class FakeContentSettings:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    identity = types.ModuleType("azure.identity")
    identity.ManagedIdentityCredential = FakeMI  # type: ignore[attr-defined]
    identity.DefaultAzureCredential = FakeDefault  # type: ignore[attr-defined]
    blob_mod = types.ModuleType("azure.storage.blob")
    blob_mod.BlobServiceClient = FakeBSC  # type: ignore[attr-defined]
    blob_mod.ContentSettings = FakeContentSettings  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "azure.identity", identity)
    monkeypatch.setitem(sys.modules, "azure.storage.blob", blob_mod)

    config = _config(
        AZURE_STORAGE_ACCOUNT_NAME="stacct001",
        AZURE_STORAGE_CONTAINER_ANNOTATIONS="annotations",
        AZURE_CLIENT_ID="00000000-0000-0000-0000-000000000000",
    )
    result = AnnotationStore.from_config(config).save(
        _invoice(), invoice_number="F1", issue_date="2026-11-20", total=1
    )
    assert result.saved_remotely is True
    assert created["mi_client_id"] == "00000000-0000-0000-0000-000000000000"
    assert created["credential"] == "FakeMI"
    assert created["account_url"] == "https://stacct001.blob.core.windows.net"
    (upload,) = created["client"].container.uploads
    assert upload["overwrite"] is False
    assert "sas" not in json.dumps(created, default=str).lower()

    # Sin client_id: DefaultAzureCredential (p. ej. `az login` en local).
    created.clear()
    AnnotationStore(account_name="stacct001", container="annotations").save(
        _invoice(), invoice_number="F1", issue_date="2026-11-20", total=1
    )
    assert created["credential"] == "FakeDefault"


def test_webapp_save_review_writes_downloadable_json(tmp_path: Path) -> None:
    webapp = _webapp(Factories(), store=_store())
    message, record, path = webapp.save_review(_invoice(), "F001-000123", "2026-11-20", "87.20")
    assert "solo-local" in message
    assert "invoice_number, total" in message
    saved = Path(path)
    assert saved.is_file()
    assert saved.is_relative_to(tmp_path)
    assert json.loads(saved.read_text(encoding="utf-8")) == record


def test_webapp_save_review_errors_are_friendly() -> None:
    webapp = _webapp(Factories(), store=_store())
    with pytest.raises(UserFacingError, match="Primero procesa"):
        webapp.save_review(None, "F1", "2026-11-20", "1")
    with pytest.raises(UserFacingError, match="Corrección no válida"):
        webapp.save_review(_invoice(), "F1", "20-11-2026", "1")


def test_end_to_end_tab1_then_review_roundtrip() -> None:
    factories = Factories(llm=None)
    factories.e02_engine = FakeHTR("F00I-000123")
    webapp = _webapp(factories, store=_store())
    res = webapp.process_document(make_fictitious_invoice())
    defaults = res.review_defaults
    _, record, _ = webapp.save_review(
        res.invoice, "F001-000123", defaults["issue_date"], defaults["total"]
    )
    assert record["document_id"] == res.invoice["document_id"]
    assert record["corrected_fields"] == ["invoice_number"]
    assert record["validation"]["valid"] is True


# --- __main__ -------------------------------------------------------------------------------


def test_selfcheck_is_offline_and_exits_zero(
    no_network: None, capsys: pytest.CaptureFixture[str]
) -> None:
    assert web_main.main(["selfcheck"]) == 0
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["ok"] is True
    assert report["storage_mode"] == "local"


def test_selfcheck_fails_on_invalid_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("E01_REVISION", "no-es-un-sha")
    assert web_main.main(["selfcheck"]) == 1
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["ok"] is False
    assert "E01_REVISION" in report["error"]


def test_main_rejects_unknown_arguments() -> None:
    assert web_main.main(["serve-now"]) == 2


def test_main_starts_uvicorn_on_all_interfaces(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    fake_uvicorn = types.ModuleType("uvicorn")

    def fake_run(app: Any, **kwargs: Any) -> None:
        calls.update(kwargs)
        calls["app"] = app

    fake_uvicorn.run = fake_run  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setenv("WEB_PORT", "8123")
    assert web_main.main([]) == 0
    assert calls["host"] == "0.0.0.0"  # noqa: S104
    assert calls["port"] == 8123
    assert calls["proxy_headers"] is True
    assert calls["app"] is not None


# --- Plantillas del dataset + UI ------------------------------------------------------------


GROUND_TRUTH = {
    "invoice_id": "S09_INV_00010",
    "label": "Perú · Limpia (S09_INV_00010)",
    "country": "PE",
    "country_name": "Perú",
    "currency": "PEN",
    "template": "layout-0",
    "degradation": "clean",
    "writer": 105,
    "fiscal_profile": "PE",
    "invoice_number": "F001-000123",
    "issue_date": "2026-11-20",
    "total": 87.2,
}


class StubSamples:
    """Repositorio de plantillas en memoria (sin `hf_hub_download`)."""

    dataset_label = "prxhh/invoice-agent-diffusion-v1@41372f5737d9"

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[str] = []

    def load_invoice(self, invoice_id: Any) -> tuple[Any, dict[str, Any]]:
        self.calls.append(f"invoice:{invoice_id}")
        if self.error is not None:
            raise self.error
        return Image.new("RGB", (3000, 1500), "white"), dict(GROUND_TRUTH)

    def load_line(self, key: Any) -> tuple[Any, str]:
        self.calls.append(f"line:{key}")
        if self.error is not None:
            raise self.error
        return Image.new("RGB", (240, 60), "white"), "F001-99869"


def _sample_webapp(factories: Factories, samples: Any, **env: Any) -> WebApp:
    config = _config(**env)
    return WebApp(config, registry=factories.registry(config), samples=samples)


def test_webapp_builds_sample_repository_from_config_without_network(no_network: None) -> None:
    webapp = _webapp(Factories())
    assert isinstance(webapp.samples, SampleRepository)
    assert webapp.samples.repo_id == "prxhh/invoice-agent-diffusion-v1"
    assert webapp.samples.revision == "41372f5737d9edda4ee48d201c9576d559499adb"
    assert "prxhh/invoice-agent-diffusion-v1@41372f5737d9" in webapp.config_details_markdown()


def test_load_sample_invoice_sets_profile_ground_truth_and_downscales() -> None:
    factories = Factories()
    webapp = _sample_webapp(factories, StubSamples())

    sel = webapp.load_sample_invoice("S09_INV_00010")

    assert sel.fiscal_profile == "PE"
    assert sel.expected["invoice_number"] == "F001-000123"
    assert max(sel.image.size) == MAX_DOCUMENT_SIDE
    assert "Valores esperados" in sel.expected_html
    assert "F001-000123" in sel.expected_html
    assert "Perú · Limpia · layout-0 · escritor 105" in sel.expected_html
    assert not any(webapp.registry.status().values()), "cargar una plantilla no crea motores"


def test_sample_errors_become_user_facing_and_offline_invoice_still_works() -> None:
    factories = Factories(llm=FakeLLM())
    samples = StubSamples(error=SampleError("sin red: usa «Factura ficticia (offline)»"))
    webapp = _sample_webapp(factories, samples)

    with pytest.raises(UserFacingError, match="Factura ficticia"):
        webapp.load_sample_invoice("S09_INV_00010")
    with pytest.raises(UserFacingError, match="Factura ficticia"):
        webapp.load_sample_line("pe-number")
    # El flujo offline sigue disponible.
    res = webapp.process_document(make_fictitious_invoice())
    assert res.invoice["document_id"].startswith("web-")
    assert "Estado" in res.kpi_html


def test_tab1_with_ground_truth_renders_kpis_and_field_matches() -> None:
    llm = FakeLLM()
    factories = Factories(llm=llm)
    factories.e02_engine = FakeHTR("F001-000123")
    webapp = _sample_webapp(factories, StubSamples())

    res = webapp.process_document(make_fictitious_invoice(), None, "e02", "GEN", GROUND_TRUTH)
    assert res.ground_truth_match == {"invoice_number": True, "issue_date": True, "total": True}
    assert res.kpi_html.count("✅ coincide con el dataset") == 3
    assert "✅ Auto-aceptada" in res.kpi_html
    assert "87.20 PEN" in res.kpi_html

    wrong = dict(GROUND_TRUTH, total=90.0)
    res = webapp.process_document(make_fictitious_invoice(), None, "e02", "GEN", wrong)
    assert res.ground_truth_match["total"] is False
    assert "⚠️ esperado: 90.00 PEN" in res.kpi_html


def test_tab1_without_ground_truth_and_needing_review_shows_amber_state() -> None:
    webapp = _webapp(Factories())  # sin LLM: respaldo determinista => revision humana
    res = webapp.process_document(make_fictitious_invoice())
    assert res.ground_truth_match == {}
    assert "⚠️ Revisión humana" in res.kpi_html
    assert "coincide" not in res.kpi_html


def test_tab1_kpis_escape_malicious_invoice_number() -> None:
    llm = FakeLLM(invoice_number="<script>alert(1)</script>")
    factories = Factories(llm=llm)
    factories.e02_engine = FakeHTR("<script>alert(1)</script>")
    webapp = _webapp(factories)
    res = webapp.process_document(make_fictitious_invoice(), None, "e02", "GEN", GROUND_TRUTH)
    assert "<script>" not in res.kpi_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in res.kpi_html


def test_tab2_line_sample_then_compare_keeps_at_most_two_trocr_models() -> None:
    factories = Factories()
    webapp = _sample_webapp(factories, StubSamples())

    image, reference = webapp.load_sample_line("pe-number")
    rows = webapp.compare_htr(image, reference)

    assert [row[0].split(" ")[0] for row in rows] == ["E00", "E01", "E02"]
    assert all(row[4] is not None for row in rows)  # CER con la referencia prellenada
    status = webapp.registry.status()
    assert sum(status[name] for name in ("e00", "e01", "e02")) <= 2
    assert status["ocr"] is False and status["llm"] is False
    # Tras la Pestana 1 (E01) siguen como maximo 2 residentes.
    webapp.registry.htr("e01")
    webapp.registry.htr("e00")
    status = webapp.registry.status()
    assert sum(status[name] for name in ("e00", "e01", "e02")) <= 2


def test_build_demo_serves_healthz_and_ui_without_engines_or_downloads(
    no_network: None,
) -> None:
    from fastapi.testclient import TestClient

    def explode(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("construir la UI no debe crear motores ni descargar plantillas")

    config = WebAppConfig.from_env({})
    registry = EngineRegistry(
        config, ocr_factory=explode, trocr_factory=explode, llm_factory=explode
    )
    samples = SampleRepository(
        config.diffusion_dataset_repo, config.diffusion_dataset_revision, downloader=explode
    )
    webapp = WebApp(config, registry=registry, samples=samples)
    client = TestClient(create_asgi_app(webapp=webapp))

    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/").status_code == 200
    ui_config = client.get("/config")
    assert ui_config.status_code == 200
    text = ui_config.text
    for label in (
        "Cargar plantilla",
        "Factura ficticia (offline)",
        "Analizar factura",
        "Cargar ejemplo",
        "JSON completo (invoice.json)",
        "Detalle de validación (esquema, aritmética y perfil fiscal)",
        "Traza del agente (herramientas, crosscheck y reintento por recorte)",
        "Revisión humana (Active Learning)",
        "S09_INV_00010",
    ):
        assert label in text, label
    assert ".ia-kpis" in text  # CSS propio aplicado
    assert not any(registry.status().values())
