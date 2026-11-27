"""Pruebas unitarias offline para motores, politica, herramientas, LLM y `InvoiceAgent`."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import types
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pytest
from PIL import Image

from invoice_agent.agent.agent import (
    _SYSTEM_PROMPT,
    InvoiceAgent,
    _extract_basic_fields,
    _strip_nulls,
)
from invoice_agent.agent.engines import (
    PaddleEngine,
    Recognition,
    TextRegion,
    TrOCREngine,
    load_document_image,
)
from invoice_agent.agent.llm import DEFAULT_TIMEOUT_S, FoundryLLMClient, LLMResponse, ToolCall
from invoice_agent.agent.policy import RoutingPolicy, route_line
from invoice_agent.agent.tools import AgentToolbox


def _make_rgb_image(width: int = 64, height: int = 32) -> Image.Image:
    return Image.new("RGB", (width, height), color=(255, 255, 255))


def _make_png_bytes(width: int = 64, height: int = 32) -> bytes:
    buf = io.BytesIO()
    _make_rgb_image(width, height).save(buf, format="PNG")
    return buf.getvalue()


class FakeOCREngine:
    def __init__(self, regions: list[TextRegion]) -> None:
        self._regions = list(regions)
        self.calls = 0

    def detect_and_recognize(self, image: Any) -> list[TextRegion]:
        self.calls += 1
        return list(self._regions)

    def recognize(self, image: Any) -> Recognition:
        self.calls += 1
        text = " ".join(r.text for r in self._regions if r.text)
        if self._regions:
            conf = sum(r.confidence for r in self._regions) / len(self._regions)
        else:
            conf = 0.0
        return Recognition(text=text, confidence=conf, engine="fake-ocr", latency_ms=1.5)


class FakeHTREngine:
    def __init__(self, mapping: dict[str, str] | None = None, default_text: str = "118.00") -> None:
        self.mapping = mapping or {}
        self.default_text = default_text
        self.calls: list[tuple[int, int]] = []

    def recognize(self, image: Any) -> Recognition:
        img = load_document_image(image)
        self.calls.append((img.width, img.height))
        key = f"{img.width}x{img.height}"
        text = self.mapping.get(key, self.default_text)
        return Recognition(text=text, confidence=0.93, engine="fake-trocr-e01", latency_ms=2.0)

    def detect_and_recognize(self, image: Any) -> list[TextRegion]:
        rec = self.recognize(image)
        return [TextRegion("r000", (0.0, 0.0, 10.0, 10.0), rec.text, rec.confidence, rec.engine)]


class ScriptedLLMClient:
    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.messages_history: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        self.messages_history.append([dict(m) for m in messages])
        if not self._responses:
            return LLMResponse(content="sin mas respuestas")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _valid_invoice(doc_id: str = "doc-happy", total: float = 118.0) -> dict[str, Any]:
    return {
        "document_id": doc_id,
        "document_type": "invoice",
        "invoice_number": "F001-00042",
        "currency": "PEN",
        "issue_date": "2026-05-01",
        "due_date": "2026-05-15",
        "subtotal": 100.0,
        "tax_total": 18.0,
        "total": total,
        "extraction": {"engine": "rapidocr+trocr-e01", "confidence": 0.92},
    }


def test_routing_policy_and_route_line() -> None:
    policy = RoutingPolicy(confidence_threshold=0.75)
    regions = [
        TextRegion("r0", (0, 0, 10, 10), "Factura", 0.95, "rapidocr"),
        TextRegion("r1", (0, 10, 20, 20), "118.00", 0.60, "rapidocr"),
        TextRegion("r2", (0, 20, 20, 30), "   ", 0.99, "rapidocr"),
    ]
    assert policy.select_region_ids(regions) == ["r1", "r2"]

    htr = FakeHTREngine(default_text="corregido")
    kept = route_line(Recognition("OK", 0.80, "rapidocr", 1.0), htr, _make_rgb_image(10, 10))
    assert kept.engine == "rapidocr"
    assert htr.calls == []

    reread = route_line(Recognition("??", 0.40, "rapidocr", 1.0), htr, _make_rgb_image(12, 8))
    assert reread.text == "corregido"
    assert reread.engine == "fake-trocr-e01"
    assert htr.calls == [(12, 8)]

    # Tambien funciona con callable sin argumentos (como evaluacion de linea en Notebook 03)
    rec_empty = Recognition("  ", 0.99, "rapidocr", 1.0)
    reread_fn = route_line(
        rec_empty,
        lambda: Recognition("leido", 0.88, "trocr-e01", 3.0),
        threshold=0.75,
    )
    assert reread_fn.text == "leido"


def test_load_document_image_and_bomb_protection() -> None:
    png = _make_png_bytes(32, 24)
    img = load_document_image(png, max_pixels=10_000)
    assert img.size == (32, 24)
    assert img.mode == "RGB"

    with pytest.raises(ValueError, match="max_pixels"):
        load_document_image(png, max_pixels=500)


def test_paddle_engine_validates_backend_without_importing_ml_libs() -> None:
    engine = PaddleEngine(backend="auto", lang="es")
    assert engine.backend == "auto"
    with pytest.raises(ValueError):
        PaddleEngine(backend="invalid")


def _install_fake_trocr(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Instala `torch` y `transformers` falsos en memoria y devuelve lo que capturan."""
    captured: dict[str, Any] = {}

    class _FakeTensor:
        def __init__(self, value: float = 0.99) -> None:
            self._value = value

        def to(self, _device: str) -> _FakeTensor:
            return self

        def max(self, dim: int = -1) -> Any:
            return types.SimpleNamespace(values=self)

        def mean(self) -> _FakeTensor:
            return self

        def item(self) -> float:
            return self._value

    @contextlib.contextmanager
    def _no_grad() -> Iterator[None]:
        yield

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.no_grad = _no_grad
    fake_torch.softmax = lambda logits, dim=-1: logits

    class _FakeEncoded:
        def __init__(self) -> None:
            self.pixel_values = _FakeTensor()

    class _FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakeProcessor:
            captured["processor"] = (model_id, kwargs)
            return cls()

        def __call__(self, images: Any, return_tensors: str = "pt") -> _FakeEncoded:
            return _FakeEncoded()

        def batch_decode(self, sequences: Any, skip_special_tokens: bool = True) -> list[str]:
            return ["Total S/ 118.00"]

    class _FakeModel:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakeModel:
            captured["model"] = (model_id, kwargs)
            return cls()

        def to(self, device: str) -> _FakeModel:
            return self

        def eval(self) -> None:
            return None

        def generate(self, pixel_values: Any, **kwargs: Any) -> Any:
            captured["generate"] = kwargs
            return types.SimpleNamespace(sequences=[[1, 2]], scores=(_FakeTensor(0.993),))

    fake_tf = types.ModuleType("transformers")
    fake_tf.TrOCRProcessor = _FakeProcessor
    fake_tf.VisionEncoderDecoderModel = _FakeModel
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    return captured


def test_trocr_engine_uses_trust_remote_code_false_and_hides_hf_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _install_fake_trocr(monkeypatch)
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_token_value")

    engine = TrOCREngine("org/trocr-e01", revision="abcdef123456", device="cpu")
    assert engine.trust_remote_code is False
    assert "hf_super_secret_token_value" not in repr(engine)

    rec = engine.recognize(_make_rgb_image(16, 8))
    assert rec.text == "Total S/ 118.00"
    assert 0.9 < rec.confidence <= 1.0
    assert captured["processor"][1]["trust_remote_code"] is False
    assert captured["processor"][1]["revision"] == "abcdef123456"
    assert captured["processor"][1]["token"] == "hf_super_secret_token_value"
    assert captured["model"][1]["trust_remote_code"] is False


def test_trocr_engine_passes_decoding_params_to_generate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _install_fake_trocr(monkeypatch)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    TrOCREngine("org/trocr-base", device="cpu").recognize(_make_rgb_image(16, 8))
    assert captured["generate"]["num_beams"] == 4
    assert captured["generate"]["max_new_tokens"] == 128
    assert captured["generate"]["return_dict_in_generate"] is True
    assert captured["generate"]["output_scores"] is True

    engine = TrOCREngine("org/trocr-base", device="cpu", num_beams=1, max_new_tokens=64)
    engine.recognize(_make_rgb_image(16, 8))
    assert captured["generate"]["num_beams"] == 1
    assert captured["generate"]["max_new_tokens"] == 64
    assert "num_beams=1" in repr(engine)

    for bad in ({"num_beams": 0}, {"max_new_tokens": 0}, {"num_beams": True}, {"num_beams": 2.0}):
        with pytest.raises(ValueError):
            TrOCREngine("org/trocr-base", **bad)


class _RecordingOpenAIClient:
    """Cliente OpenAI/AzureOpenAI falso que registra init y kwargs de `create`."""

    instances: list[_RecordingOpenAIClient] = []

    def __init__(self, kind: str, **init_kwargs: Any) -> None:
        self.kind = kind
        self.init_kwargs = init_kwargs
        self.create_kwargs: dict[str, Any] | None = None
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))
        _RecordingOpenAIClient.instances.append(self)

    def _create(self, **kwargs: Any) -> Any:
        self.create_kwargs = kwargs
        message = types.SimpleNamespace(content='{"document_id": "d1"}', tool_calls=None)
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=message, finish_reason="stop")]
        )


def _install_fake_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    _RecordingOpenAIClient.instances.clear()
    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = lambda **kw: _RecordingOpenAIClient("OpenAI", **kw)
    fake_openai.AzureOpenAI = lambda **kw: _RecordingOpenAIClient("AzureOpenAI", **kw)
    monkeypatch.setitem(sys.modules, "openai", fake_openai)


_FOUNDRY_ENV = {
    "FOUNDRY_API_KEY": "sk-foundry-secret-1234567890",
    "FOUNDRY_DEPLOYMENT": "gpt-5-mini",
}


def test_foundry_v1_endpoint_uses_openai_base_url_and_omits_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_openai(monkeypatch)
    endpoint = "https://recurso.openai.azure.com/openai/v1/"
    client = FoundryLLMClient(env={**_FOUNDRY_ENV, "FOUNDRY_ENDPOINT": endpoint})
    response = client.chat([{"role": "user", "content": "hola"}])

    (sdk,) = _RecordingOpenAIClient.instances
    assert sdk.kind == "OpenAI"
    assert sdk.init_kwargs["base_url"] == endpoint
    assert sdk.init_kwargs["max_retries"] == 0
    assert "api_version" not in sdk.init_kwargs
    assert sdk.create_kwargs is not None
    assert sdk.create_kwargs["model"] == "gpt-5-mini"
    assert "temperature" not in sdk.create_kwargs
    assert "max_tokens" not in sdk.create_kwargs
    assert "max_completion_tokens" not in sdk.create_kwargs
    assert response.content == '{"document_id": "d1"}'


def test_foundry_classic_endpoint_uses_azure_openai_and_optional_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_openai(monkeypatch)
    env = {
        **_FOUNDRY_ENV,
        "FOUNDRY_ENDPOINT": "https://recurso.openai.azure.com",
        "FOUNDRY_DEPLOYMENT": "gpt-4o-mini",
    }
    client = FoundryLLMClient(env=env, temperature=0.0, max_completion_tokens=512)
    client.chat([{"role": "user", "content": "hola"}])

    (sdk,) = _RecordingOpenAIClient.instances
    assert sdk.kind == "AzureOpenAI"
    assert sdk.init_kwargs["azure_endpoint"] == "https://recurso.openai.azure.com"
    assert sdk.init_kwargs["api_version"]
    assert sdk.create_kwargs is not None
    assert sdk.create_kwargs["temperature"] == 0.0
    assert sdk.create_kwargs["max_completion_tokens"] == 512
    assert "max_tokens" not in sdk.create_kwargs


def test_foundry_reasoning_deployment_never_sends_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_openai(monkeypatch)
    env = {**_FOUNDRY_ENV, "FOUNDRY_ENDPOINT": "https://recurso.openai.azure.com/openai/v1/"}
    with pytest.warns(UserWarning, match="temperature"):
        client = FoundryLLMClient(env=env, temperature=0.0, max_completion_tokens=256)
    client.chat([{"role": "user", "content": "hola"}])

    (sdk,) = _RecordingOpenAIClient.instances
    assert sdk.create_kwargs is not None
    assert "temperature" not in sdk.create_kwargs
    assert sdk.create_kwargs["max_completion_tokens"] == 256

    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="max_completion_tokens"):
            FoundryLLMClient(env=env, max_completion_tokens=bad)  # type: ignore[arg-type]


def test_foundry_default_timeout_and_reasoning_effort_only_for_reasoning_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DEFAULT_TIMEOUT_S == 90.0
    _install_fake_openai(monkeypatch)
    v1_env = {**_FOUNDRY_ENV, "FOUNDRY_ENDPOINT": "https://recurso.openai.azure.com/openai/v1/"}

    client = FoundryLLMClient(env=v1_env)
    assert client.timeout_s == 90.0
    assert client.reasoning_effort == "low"
    client.chat([{"role": "user", "content": "hola"}])
    (sdk,) = _RecordingOpenAIClient.instances
    assert sdk.init_kwargs["timeout"] == 90.0
    assert sdk.create_kwargs is not None
    assert sdk.create_kwargs["reasoning_effort"] == "low"
    assert sdk.create_kwargs["timeout"] == 90.0
    assert "temperature" not in sdk.create_kwargs

    # gpt-4o-mini no es modelo de razonamiento: nunca recibe reasoning_effort.
    _RecordingOpenAIClient.instances.clear()
    classic_env = {
        **_FOUNDRY_ENV,
        "FOUNDRY_ENDPOINT": "https://recurso.openai.azure.com",
        "FOUNDRY_DEPLOYMENT": "gpt-4o-mini",
    }
    FoundryLLMClient(env=classic_env).chat([{"role": "user", "content": "hola"}])
    (sdk_4o,) = _RecordingOpenAIClient.instances
    assert sdk_4o.create_kwargs is not None
    assert "reasoning_effort" not in sdk_4o.create_kwargs

    # None lo omite incluso en gpt-5-mini; valores no permitidos se rechazan.
    _RecordingOpenAIClient.instances.clear()
    FoundryLLMClient(env=v1_env, reasoning_effort=None).chat([{"role": "user", "content": "x"}])
    (sdk_none,) = _RecordingOpenAIClient.instances
    assert sdk_none.create_kwargs is not None
    assert "reasoning_effort" not in sdk_none.create_kwargs

    _RecordingOpenAIClient.instances.clear()
    FoundryLLMClient(env=v1_env, reasoning_effort="minimal").chat(
        [{"role": "user", "content": "x"}]
    )
    assert _RecordingOpenAIClient.instances[0].create_kwargs["reasoning_effort"] == "minimal"

    for bad in ("extreme", "LOW", ""):
        with pytest.raises(ValueError, match="reasoning_effort"):
            FoundryLLMClient(env=v1_env, reasoning_effort=bad)


def test_foundry_llm_client_env_only_and_secret_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_key = "sk-foundry-secret-1234567890"
    env = {
        "FOUNDRY_ENDPOINT": "https://foundry.example.azure.com",
        "FOUNDRY_API_KEY": secret_key,
        "FOUNDRY_DEPLOYMENT": "gpt-4o-mini",
    }

    class _BoomAzureOpenAI:
        def __init__(self, **_kwargs: Any) -> None:
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._fail))

        def _fail(self, **_kwargs: Any) -> None:
            raise RuntimeError(f"401 Unauthorized Bearer {secret_key} api_key={secret_key}")

    fake_openai = types.ModuleType("openai")
    fake_openai.AzureOpenAI = _BoomAzureOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    client = FoundryLLMClient(timeout_s=15.0, env=env)
    assert secret_key not in repr(client)

    with pytest.raises(RuntimeError) as exc_info:
        client.chat([{"role": "user", "content": "hola"}])
    assert secret_key not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    with pytest.raises(ValueError, match="https://"):
        FoundryLLMClient(env={**env, "FOUNDRY_ENDPOINT": "http://insecure.local"})


def test_agent_toolbox_clamps_bbox_and_rejects_invalid_region_ids() -> None:
    ocr = FakeOCREngine(
        [
            TextRegion("r000", (-10.0, -5.0, 100.0, 50.0), "manuscrito", 0.4, "fake-ocr"),
        ]
    )
    htr = FakeHTREngine()
    toolbox = AgentToolbox(_make_rgb_image(32, 24), ocr, htr)

    regions = toolbox.ocr_document()
    assert len(regions) == 1
    out = toolbox.read_handwritten(["r000"], model="e01")
    assert out["results"][0]["text"] == "118.00"
    assert htr.calls == [(32, 24)]  # acotado a los limites de la imagen

    with pytest.raises(ValueError, match="region_id"):
        toolbox.read_handwritten(["no_existe"])

    bad_dispatch = toolbox.dispatch("unknown_tool", {})
    assert bad_dispatch["ok"] is False


def test_invoice_agent_happy_path_rereads_trocr_and_logs_trace() -> None:
    ocr = FakeOCREngine(
        [
            TextRegion("r000", (0, 0, 40, 10), "Subtotal 100.00", 0.96, "rapidocr"),
            TextRegion("r001", (0, 10, 40, 20), "???", 0.35, "rapidocr"),
        ]
    )
    htr = FakeHTREngine(default_text="Total 118.00")
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "call-1",
                        "read_handwritten",
                        {"region_ids": ["r001"], "model": "e01"},
                    ),
                )
            ),
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "call-2",
                        "validate_invoice",
                        {"invoice": _valid_invoice("doc-happy")},
                    ),
                )
            ),
        ]
    )

    agent = InvoiceAgent(ocr, htr, llm_client=llm)
    invoice, trace = agent.run(_make_png_bytes(64, 32), document_id="doc-happy")

    assert invoice["document_id"] == "doc-happy"
    assert invoice["extraction"]["needs_review"] is False
    assert htr.calls == [(40, 10)]
    actions = [entry["action"] for entry in trace]
    assert actions == [
        "ocr_document",
        "llm_turn",
        "tool:read_handwritten",
        "llm_turn",
        "tool:validate_invoice",
    ]
    serialized = json.dumps(trace)
    assert "bytes:" not in serialized


def test_invoice_agent_retries_once_on_validation_error_and_converges() -> None:
    ocr = FakeOCREngine([TextRegion("r000", (0, 0, 20, 10), "118.00", 0.50, "rapidocr")])
    htr = FakeHTREngine(default_text="118.00")
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "call-1",
                        "validate_invoice",
                        {"invoice": _valid_invoice("doc-retry", total=999.0)},
                    ),
                )
            ),
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "call-2",
                        "read_handwritten",
                        {"region_ids": ["r000"], "model": "e01"},
                    ),
                )
            ),
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "call-3",
                        "validate_invoice",
                        {"invoice": _valid_invoice("doc-retry", total=118.0)},
                    ),
                )
            ),
        ]
    )

    agent = InvoiceAgent(ocr, htr, llm_client=llm, max_steps=6)
    invoice, trace = agent.run(_make_rgb_image(32, 32), document_id="doc-retry")
    assert invoice["total"] == 118.0
    assert invoice["extraction"]["needs_review"] is False
    assert llm.calls == 3
    assert any(e["action"] == "tool:read_handwritten" for e in trace)


def test_invoice_agent_second_validation_failure_triggers_fallback() -> None:
    ocr = FakeOCREngine([TextRegion("r000", (0, 0, 20, 10), "118.00", 0.50, "rapidocr")])
    htr = FakeHTREngine(default_text="118.00")
    bad_call_1 = ToolCall("call-1", "validate_invoice", {"invoice": _valid_invoice("doc-f", 999.0)})
    bad_call_2 = ToolCall("call-2", "validate_invoice", {"invoice": _valid_invoice("doc-f", 888.0)})
    ok_call_3 = ToolCall("call-3", "validate_invoice", {"invoice": _valid_invoice("doc-f", 118.0)})
    llm = ScriptedLLMClient(
        [
            LLMResponse(tool_calls=(bad_call_1,)),
            LLMResponse(tool_calls=(bad_call_2,)),
            LLMResponse(tool_calls=(ok_call_3,)),
        ]
    )

    agent = InvoiceAgent(ocr, htr, llm_client=llm, max_steps=6)
    invoice, trace = agent.run(_make_rgb_image(32, 32), document_id="doc-f")
    assert llm.calls == 2
    assert invoice["extraction"]["needs_review"] is True
    assert trace[-1]["action"] == "deterministic_fallback"
    assert trace[-1]["reason"] == "validation_retry_exhausted"


def test_invoice_agent_llm_failure_and_none_fallback_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ocr = FakeOCREngine(
        [
            TextRegion("r000", (0, 0, 20, 10), "F001", 0.95, "rapidocr"),
            TextRegion("r001", (0, 10, 20, 20), "dudoso", 0.40, "rapidocr"),
        ]
    )
    htr = FakeHTREngine(default_text="118.00")

    # Caso 1: llm_client=None
    agent_no_llm = InvoiceAgent(ocr, htr, llm_client=None)
    inv_none, trace_none = agent_no_llm.run(_make_rgb_image(32, 32), document_id="doc-no-llm")
    assert inv_none["extraction"]["needs_review"] is True
    assert trace_none[-1]["action"] == "deterministic_fallback"
    assert trace_none[-1]["reason"] == "llm_client_not_configured"
    assert trace_none[-1]["reread_region_ids"] == ["r001"]

    # Caso 2: excepcion del LLM que intenta filtrar un secreto en su mensaje
    secret_token = "foundry-key-never-in-trace"
    monkeypatch.setenv("FOUNDRY_API_KEY", secret_token)
    failing_llm = ScriptedLLMClient([RuntimeError(f"Bearer {secret_token} fallo red")])
    agent_err = InvoiceAgent(ocr, htr, llm_client=failing_llm)
    inv_err, trace_err = agent_err.run(_make_rgb_image(32, 32), document_id="doc-err")

    assert inv_err["extraction"]["needs_review"] is True
    assert any(e["action"] == "llm_error" for e in trace_err)
    assert trace_err[-1]["action"] == "deterministic_fallback"
    assert trace_err[-1]["reason"] == "llm_error"
    dumped = json.dumps(trace_err)
    assert secret_token not in dumped
    assert "[REDACTED]" in dumped


def test_invoice_agent_respects_hard_max_steps_limit() -> None:
    ocr = FakeOCREngine([TextRegion("r000", (0, 0, 10, 10), "x", 0.30, "rapidocr")])
    htr = FakeHTREngine()
    infinite_tool_calls = [
        LLMResponse(tool_calls=(ToolCall(f"c-{i}", "read_handwritten", {"region_ids": ["r000"]}),))
        for i in range(12)
    ]
    llm = ScriptedLLMClient(infinite_tool_calls)
    agent = InvoiceAgent(ocr, htr, llm_client=llm, max_steps=6)

    invoice, trace = agent.run(_make_rgb_image(32, 32), document_id="doc-cap")
    assert llm.calls <= 6
    assert invoice["extraction"]["needs_review"] is True
    assert trace[-1]["action"] == "deterministic_fallback"
    assert trace[-1]["reason"] == "max_steps_exceeded"


def test_system_prompt_embeds_invoice_schema_keys_and_rules() -> None:
    for key in (
        "document_id",
        "source_dataset_id",
        "document_type",
        "language",
        "invoice_number",
        "issue_date",
        "due_date",
        "currency",
        "vendor",
        "customer",
        "line_items",
        "unit_price",
        "subtotal",
        "tax_total",
        "total",
        "extraction",
        "needs_review",
    ):
        assert key in _SYSTEM_PROMPT
    assert "null" in _SYSTEM_PROMPT
    assert "YYYY-MM-DD" in _SYSTEM_PROMPT
    assert "validate_invoice" in _SYSTEM_PROMPT


def test_system_prompt_does_not_suggest_a_literal_dataset_id() -> None:
    # Un ejemplo literal ("DS-03") inducia al LLM a copiarlo en facturas ajenas al benchmark.
    assert "DS-03" not in _SYSTEM_PROMPT
    assert "omite si el texto no indica un dataset" in _SYSTEM_PROMPT


def test_strip_nulls_removes_none_and_empty_objects_without_mutating() -> None:
    raw = {
        "document_id": "doc-n",
        "invoice_number": "INV-9",
        "due_date": None,
        "vendor": {"name": None, "tax_id": None},
        "customer": {"name": "ACME", "address": None},
        "line_items": [None, {"description": None}, {"description": "A", "amount": 10.0}],
        "total": 0,
        "extraction": {"engine": "x", "needs_review": False, "confidence": None},
    }
    original = json.loads(json.dumps(raw))
    cleaned = _strip_nulls(raw)
    assert raw == original
    assert cleaned == {
        "document_id": "doc-n",
        "invoice_number": "INV-9",
        "customer": {"name": "ACME"},
        "line_items": [{"description": "A", "amount": 10.0}],
        "total": 0,
        "extraction": {"engine": "x", "needs_review": False},
    }


def test_invoice_agent_strips_llm_nulls_before_validation() -> None:
    ocr = FakeOCREngine([TextRegion("r000", (0, 0, 20, 10), "Total 118.00", 0.95, "rapidocr")])
    htr = FakeHTREngine()
    with_nulls = {
        **_valid_invoice("doc-null"),
        "due_date": None,
        "vendor": {"name": None, "tax_id": None, "address": None},
        "line_items": None,
    }
    llm = ScriptedLLMClient(
        [LLMResponse(tool_calls=(ToolCall("c-1", "validate_invoice", {"invoice": with_nulls}),))]
    )
    invoice, trace = InvoiceAgent(ocr, htr, llm_client=llm).run(
        _make_rgb_image(32, 32), document_id="doc-null"
    )
    assert llm.calls == 1
    assert trace[-1]["action"] == "tool:validate_invoice"
    assert trace[-1]["result"]["valid"] is True
    assert "due_date" not in invoice and "vendor" not in invoice and "line_items" not in invoice
    assert None not in invoice.values()
    assert invoice["extraction"]["needs_review"] is False

    # Mismo caso cuando el LLM responde el JSON como contenido (con nulls) en lugar de tool.
    llm_content = ScriptedLLMClient([LLMResponse(content=json.dumps(with_nulls))])
    inv_content, _ = InvoiceAgent(ocr, htr, llm_client=llm_content).run(
        _make_rgb_image(32, 32), document_id="doc-null"
    )
    assert "due_date" not in inv_content
    assert inv_content["total"] == 118.0


def test_deterministic_fallback_extracts_basic_fields_from_ocr_text() -> None:
    ocr = FakeOCREngine(
        [
            TextRegion("r000", (0, 0, 40, 10), "ACME Corp", 0.97, "rapidocr"),
            TextRegion("r001", (0, 10, 40, 20), "Invoice No. INV-2024-0042", 0.95, "rapidocr"),
            TextRegion("r002", (0, 20, 40, 30), "Invoice Date: March 5, 2024", 0.94, "rapidocr"),
            TextRegion("r003", (0, 30, 40, 40), "Due Date: 04/04/2024", 0.94, "rapidocr"),
            TextRegion("r004", (0, 40, 40, 50), "Subtotal $1,000.00", 0.93, "rapidocr"),
            TextRegion("r005", (0, 50, 40, 60), "Total Tax $180.00", 0.93, "rapidocr"),
            TextRegion("r006", (0, 60, 40, 70), "Total Due: $1,180.50", 0.92, "rapidocr"),
        ]
    )
    agent = InvoiceAgent(ocr, FakeHTREngine(), llm_client=None)
    invoice, trace = agent.run(_make_rgb_image(64, 80), document_id="doc-fb")

    assert invoice["invoice_number"] == "INV-2024-0042"
    assert invoice["issue_date"] == "2024-03-05"
    assert invoice["total"] == 1180.5
    assert invoice["extraction"]["needs_review"] is True
    assert trace[-1]["action"] == "deterministic_fallback"
    assert trace[-1]["extracted_fields"] == ["invoice_number", "issue_date", "total"]
    assert trace[-1]["validation"]["valid"] is True


def test_deterministic_fallback_without_fields_keeps_needs_review() -> None:
    ocr = FakeOCREngine([TextRegion("r000", (0, 0, 20, 10), "Gracias", 0.95, "rapidocr")])
    invoice, trace = InvoiceAgent(ocr, FakeHTREngine(), llm_client=None).run(
        _make_rgb_image(32, 32), document_id="doc-vacio"
    )
    assert not {"invoice_number", "issue_date", "total"} & invoice.keys()
    assert invoice["extraction"]["needs_review"] is True
    assert any("faltan campos clave" in w for w in trace[-1]["validation"]["warnings"])


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (
            ["Factura N° F001-00042", "Fecha de emision: 15/03/2026", "Importe Total S/ 1.234,50"],
            {"invoice_number": "F001-00042", "issue_date": "2026-03-15", "total": 1234.5},
        ),
        (
            ["INVOICE # 7781", "Date 2025-12-01", "Grand Total USD 99"],
            {"invoice_number": "7781", "issue_date": "2025-12-01", "total": 99.0},
        ),
        (
            ["Invoice Number: A-19", "12/31/2025", "Amount Due", "€ 2,500.00"],
            {"invoice_number": "A-19", "issue_date": "2025-12-31", "total": 2500.0},
        ),
        (
            ["Ref INV-77", "Subtotal 50.00", "Total Tax 9.00", "Total: 59.00"],
            {"invoice_number": "INV-77", "total": 59.0},
        ),
        (["Invoice Date", "sin numeros"], {}),
    ],
)
def test_extract_basic_fields_patterns(lines: list[str], expected: dict[str, Any]) -> None:
    assert _extract_basic_fields(lines) == expected
