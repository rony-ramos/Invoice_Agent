"""Pruebas offline de precision: verificacion cruzada, ruta VLM en el agente y metricas."""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from PIL import Image

from invoice_agent.agent.agent import InvoiceAgent
from invoice_agent.agent.crosscheck import cross_check_invoice, normalize_identifier
from invoice_agent.agent.engines import Recognition, TextRegion
from invoice_agent.agent.llm import LLMResponse, ToolCall
from invoice_agent.evaluation import review_metrics

# --- Verificacion cruzada ------------------------------------------------------------------


def _supported(field: str, value: Any, *texts: str) -> bool:
    report = cross_check_invoice({field: value}, texts, fields=(field,))
    return report["fields"][field]["supported"]


@pytest.mark.parametrize(
    ("value", "texts", "expected"),
    [
        # Errores reales del VLM en DS-03: digito inicial perdido o cambiado.
        ("058", ["Invoice No: 9518"], False),
        ("0268", ["Invoice #", "9268"], False),
        ("518", ["Invoice No: 9518"], False),
        ("9518", ["Invoice No: 9518"], True),
        # Confusiones OCR O->0 e I/L->1 no cuentan como discrepancia.
        ("F001-000123", ["Factura Nro.:", "F00l-0OO123"], True),
        # Identificador partido por el OCR en tokens consecutivos.
        ("INV-2024-001", ["INV 2024 001"], True),
        # Parte de un identificador compuesto.
        ("123", ["INV-123"], True),
        ("F001-000124", ["F001-000123"], False),
    ],
)
def test_invoice_number_requires_whole_token_evidence(
    value: str, texts: list[str], expected: bool
) -> None:
    assert _supported("invoice_number", value, *texts) is expected


@pytest.mark.parametrize(
    ("value", "texts", "expected"),
    [
        (1234.5, ["Total: $1,234.50"], True),
        (1234.5, ["Importe total S/ 1.234,50"], True),
        (87.2, ["87.20"], True),
        (87.2, ["87.21"], True),
        (872.0, ["87.20"], False),
        (87.2, ["Subtotal 73.90", "IGV 13.30"], False),
        (True, ["1"], False),
    ],
)
def test_total_requires_matching_amount(value: Any, texts: list[str], expected: bool) -> None:
    assert _supported("total", value, *texts) is expected


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        (["Fecha: 20/11/2026"], True),
        (["Date: 11/20/2026"], True),
        (["Date: 05/11/2026"], False),
        (["Nov 20, 2026"], True),
        (["20 Nov 2026"], True),
        (["20 de noviembre de 2026"], True),
        (["2026/11/20"], True),
        (["2026-11-20"], True),
        (["2026-11-21"], False),
        ([], False),
    ],
)
def test_issue_date_requires_matching_date(texts: list[str], expected: bool) -> None:
    assert _supported("issue_date", "2026-11-20", *texts) is expected


def test_cross_check_reports_unsupported_and_skips_absent_fields() -> None:
    report = cross_check_invoice(
        {"invoice_number": "058", "total": 87.2, "document_id": "d"},
        ["Invoice 9518", "Total 87.20"],
    )
    assert report["unsupported"] == ["invoice_number"]
    assert report["all_supported"] is False
    assert set(report["fields"]) == {"invoice_number", "total"}
    assert cross_check_invoice({"document_id": "d"}, [])["all_supported"] is True


def test_normalize_identifier() -> None:
    assert normalize_identifier(" f00l-0oo123 ") == "F001000123"
    assert normalize_identifier("#INV/2024.001") == "1NV2024001"


# --- Homografos, anos de 2 digitos y prefijos de numeracion -------------------------------


@pytest.mark.parametrize(
    ("value", "texts"),
    [
        (505.45, ["SOS.4S"]),
        (505.45, ["Importe total: SOS.4S SOLES"]),
        (505.45, ["S/ SOS.4S"]),
        (59000.0, ["S9.000"]),
        (1.5, ["Total l.5O"]),
    ],
)
def test_total_accepts_ocr_homographs_in_numeric_tokens(value: float, texts: list[str]) -> None:
    assert _supported("total", value, *texts) is True


@pytest.mark.parametrize(
    ("text", "forbidden"),
    [
        ("SOLES", ()),
        ("SAC", ()),
        ("S/N", ()),
        ("S001-012", (5001.0, 5001.012)),
        ("S001-0010", (5001.0, 50010010.0)),
        ("B001-005", (8001.0,)),
        ("IO", (10.0,)),
    ],
)
def test_homographs_never_touch_words_or_series(text: str, forbidden: tuple[float, ...]) -> None:
    from invoice_agent.agent.crosscheck import _amounts

    amounts = _amounts([text])
    if not any(ch.isdigit() for ch in text):
        assert amounts == []
    for value in forbidden:
        assert value not in amounts
    assert _supported("total", 5001.0, text) is False


def test_series_identifier_is_not_altered_by_homograph_rules() -> None:
    assert _supported("invoice_number", "S001-0010", "Serie S001-0010") is True
    assert _supported("invoice_number", "5001-0010", "Serie S001-0010") is False


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        (["Fecha: 15-5-26"], "2026-05-15"),
        (["Fecha: 15/05/26"], "2026-05-15"),
        (["Date: 5/15/26"], "2026-05-15"),
        (["Fecha 01.02.69"], "2069-02-01"),
        (["Fecha 01.02.70"], "1970-02-01"),
    ],
)
def test_issue_date_accepts_two_digit_years(texts: list[str], expected: str) -> None:
    assert _supported("issue_date", expected, *texts) is True


@pytest.mark.parametrize("text", ["15-05/26", "F001-15-5-26", "15-5-260", "Ref 15-5-26-1"])
def test_two_digit_year_rule_ignores_numbers_embedded_in_codes(text: str) -> None:
    assert _supported("issue_date", "2026-05-15", text) is False


@pytest.mark.parametrize(
    "text",
    [
        "N.º F001-00123",
        "Nº F001-00123",
        "N°F001-00123",
        "Nro. F001-00123",
        "Nro.F001-00123",
        "No.F001-00123",
        "Factura N.ºF001-00123",
    ],
)
def test_invoice_number_tolerates_numbering_prefixes(text: str) -> None:
    assert _supported("invoice_number", "F001-00123", text) is True


@pytest.mark.parametrize("text", ["Nro.9518", "N.º 9518", "No.9518", "Invoice No: 9518"])
def test_numbering_prefixes_keep_short_substring_protection(text: str) -> None:
    assert _supported("invoice_number", "518", text) is False
    assert _supported("invoice_number", "9518", text) is True


# --- Agente: ruta VLM + verificacion cruzada -------------------------------------------------


class FakeOCR:
    def __init__(self, regions: list[TextRegion]) -> None:
        self.regions = regions

    def detect_and_recognize(self, image: Any) -> list[TextRegion]:
        return list(self.regions)

    def recognize(self, image: Any) -> Recognition:
        return Recognition("", 0.0, "fake", 1.0)


class FakeHTR:
    def __init__(self, text: str) -> None:
        self.text = text

    def recognize(self, image: Any) -> Recognition:
        return Recognition(self.text, 0.9, "fake-e01", 1.0)

    def detect_and_recognize(self, image: Any) -> list[TextRegion]:
        return []


class ValidatingLLM:
    """Valida la factura dada en el primer turno y guarda los mensajes recibidos."""

    def __init__(self, invoice_number: str, total: float = 87.2) -> None:
        self.invoice_number = invoice_number
        self.total = total
        self.messages: list[dict[str, Any]] = []

    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Any = None) -> LLMResponse:
        self.messages = [dict(m) for m in messages]
        content = messages[1]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        invoice = {
            "document_id": json.loads(text)["document_id"],
            "document_type": "invoice",
            "invoice_number": self.invoice_number,
            "issue_date": "2026-11-20",
            "total": self.total,
            "extraction": {"engine": "fake-llm", "confidence": 0.9},
        }
        return LLMResponse(tool_calls=(ToolCall("c1", "validate_invoice", {"invoice": invoice}),))


def _regions(number_text: str = "9518", number_conf: float = 0.95) -> list[TextRegion]:
    return [
        TextRegion("r0", (10, 10, 200, 40), "Invoice No:", 0.97, "fake"),
        TextRegion("r1", (210, 10, 400, 40), number_text, number_conf, "fake"),
        TextRegion("r2", (10, 60, 200, 90), "Date: 20/11/2026", 0.96, "fake"),
        TextRegion("r3", (10, 110, 200, 140), "Total 87.20", 0.96, "fake"),
    ]


def _page(width: int = 2400, height: int = 1200) -> Image.Image:
    return Image.new("RGB", (width, height), "white")


def test_vision_sends_page_image_inside_the_agent_loop() -> None:
    llm = ValidatingLLM("9518")
    agent = InvoiceAgent(
        FakeOCR(_regions()), FakeHTR("x"), llm_client=llm, vision=True, vision_max_side=1000
    )
    invoice, trace = agent.run(_page(), document_id="doc-v")

    system, user = llm.messages[0], llm.messages[1]
    assert "IMAGEN DE LA PAGINA" in system["content"]
    text_part, image_part = user["content"]
    assert text_part["type"] == "text"
    assert json.loads(text_part["text"])["document_id"] == "doc-v"
    assert image_part["type"] == "image_url"
    assert image_part["image_url"]["detail"] == "high"
    url = image_part["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    sent = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert sent.format == "JPEG"
    assert sent.size == (1000, 500)

    vision_step = next(s for s in trace if s["action"] == "vision_input")
    assert (vision_step["width"], vision_step["height"]) == (1000, 500)
    assert "base64" not in json.dumps(trace)
    assert invoice["invoice_number"] == "9518"


def test_without_vision_the_user_message_stays_plain_text() -> None:
    llm = ValidatingLLM("9518")
    InvoiceAgent(FakeOCR(_regions()), FakeHTR("x"), llm_client=llm).run(_page(400, 200))
    assert isinstance(llm.messages[1]["content"], str)
    assert "IMAGEN DE LA PAGINA" not in llm.messages[0]["content"]


def test_cross_check_flags_vlm_leading_digit_error() -> None:
    agent = InvoiceAgent(
        FakeOCR(_regions()),
        FakeHTR("x"),
        llm_client=ValidatingLLM("058"),
        vision=True,
        cross_check=True,
    )
    invoice, trace = agent.run(_page(800, 400))
    assert invoice["invoice_number"] == "058"
    assert invoice["extraction"]["needs_review"] is True
    check = next(s for s in trace if s["action"] == "cross_check")
    assert check["unsupported"] == ["invoice_number"]
    assert check["fields"]["total"]["supported"] is True
    assert check["needs_review"] is True


def test_cross_check_accepts_fully_supported_invoice() -> None:
    agent = InvoiceAgent(
        FakeOCR(_regions()), FakeHTR("x"), llm_client=ValidatingLLM("9518"), cross_check=True
    )
    invoice, trace = agent.run(_page(800, 400))
    assert invoice["extraction"]["needs_review"] is False
    check = next(s for s in trace if s["action"] == "cross_check")
    assert check["all_supported"] is True


def test_cross_check_uses_trocr_rereads_as_evidence() -> None:
    # El OCR no leyo el numero (conf baja); TrOCR-E01 lo relee y respalda al LLM.
    regions = _regions(number_text="?5l8", number_conf=0.2)
    agent = InvoiceAgent(
        FakeOCR(regions),
        FakeHTR("9518"),
        llm_client=_ScriptedRereadThenValidate("9518"),
        cross_check=True,
    )
    invoice, trace = agent.run(_page(800, 400))
    assert invoice["extraction"]["needs_review"] is False
    assert next(s for s in trace if s["action"] == "cross_check")["all_supported"] is True


class _ScriptedRereadThenValidate(ValidatingLLM):
    def __init__(self, invoice_number: str) -> None:
        super().__init__(invoice_number)
        self.turn = 0

    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Any = None) -> LLMResponse:
        self.turn += 1
        if self.turn == 1:
            return LLMResponse(
                tool_calls=(ToolCall("c0", "read_handwritten", {"region_ids": ["r1"]}),)
            )
        return super().chat(messages, tools)


def test_cross_check_is_off_by_default_to_reproduce_m3() -> None:
    agent = InvoiceAgent(FakeOCR(_regions()), FakeHTR("x"), llm_client=ValidatingLLM("058"))
    invoice, trace = agent.run(_page(800, 400))
    assert invoice["extraction"]["needs_review"] is False
    assert not any(s["action"] == "cross_check" for s in trace)


class _VendorLLM(ValidatingLLM):
    def __init__(self, tax_id: str) -> None:
        super().__init__("9518")
        self.tax_id = tax_id

    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Any = None) -> LLMResponse:
        response = super().chat(messages, tools)
        invoice = dict(response.tool_calls[0].arguments["invoice"])
        invoice.update(currency="PEN", vendor={"name": "Proveedor ficticio", "tax_id": self.tax_id})
        return LLMResponse(tool_calls=(ToolCall("c1", "validate_invoice", {"invoice": invoice}),))


@pytest.mark.parametrize(
    ("profile", "tax_id", "needs_review"),
    [("GEN", "123", False), ("PE", "20000000001", False), ("PE", "20000000002", True)],
)
def test_agent_applies_the_fiscal_profile_to_the_final_validation(
    profile: str, tax_id: str, needs_review: bool
) -> None:
    agent = InvoiceAgent(
        FakeOCR(_regions()), FakeHTR("x"), llm_client=_VendorLLM(tax_id), fiscal_profile=profile
    )
    invoice, _ = agent.run(_page(800, 400))
    assert invoice["vendor"]["tax_id"] == tax_id
    assert invoice["extraction"]["needs_review"] is needs_review


def test_agent_tool_reports_fiscal_errors_to_the_llm() -> None:
    agent = InvoiceAgent(
        FakeOCR(_regions()), FakeHTR("x"), llm_client=_VendorLLM("123"), fiscal_profile="PE"
    )
    invoice, trace = agent.run(_page(800, 400))
    tool_steps = [s for s in trace if s["action"] == "tool:validate_invoice"]
    assert tool_steps and tool_steps[0]["result"]["fiscal_errors"]
    assert invoice["extraction"]["needs_review"] is True
    with pytest.raises(ValueError, match="fiscal_profile"):
        InvoiceAgent(FakeOCR([]), FakeHTR("x"), fiscal_profile="MX")


def test_vision_max_side_is_validated() -> None:
    with pytest.raises(ValueError, match="vision_max_side"):
        InvoiceAgent(FakeOCR([]), FakeHTR("x"), vision_max_side=100)


# --- Metricas de revision ------------------------------------------------------------------


def test_review_metrics_exposes_silent_errors() -> None:
    # 4 docs: 2 correctos autoaceptados, 1 erroneo autoaceptado (silencioso), 1 erroneo marcado.
    records = [
        {"needs_review": False, "correct": True},
        {"needs_review": False, "correct": True},
        {"needs_review": False, "correct": False},
        {"needs_review": True, "correct": False},
    ]
    metrics = review_metrics(records)
    assert metrics["n"] == 4
    assert metrics["auto_accepted"] == 3
    assert metrics["auto_accept_rate"] == 0.75
    assert metrics["auto_accept_precision"] == pytest.approx(2 / 3)
    assert metrics["silent_errors"] == 1
    assert metrics["documents_with_errors"] == 2
    assert metrics["error_catch_rate"] == 0.5


def test_review_metrics_edge_cases() -> None:
    all_review = review_metrics([{"needs_review": True, "correct": True}])
    assert all_review["auto_accept_precision"] is None
    assert all_review["error_catch_rate"] is None
    assert review_metrics([])["auto_accept_rate"] == 0.0
    with pytest.raises(ValueError, match="needs_review"):
        review_metrics([{"needs_review": "no", "correct": True}])


# --- Reintento visual focalizado por recorte -------------------------------------------------


class CropAwareLLM:
    """Primer turno: valida `first_number`; llamada de recorte (sin tools): `crop_answer`."""

    def __init__(self, first_number: str, crop_answer: Mapping[str, Any] | None = None) -> None:
        self.first_number = first_number
        self.crop_answer = dict(crop_answer or {})
        self.calls: list[list[dict[str, Any]]] = []

    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Any = None) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        if tools is None:
            return LLMResponse(content=json.dumps(self.crop_answer))
        content = messages[1]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        invoice = {
            "document_id": json.loads(text)["document_id"],
            "document_type": "invoice",
            "invoice_number": self.first_number,
            "issue_date": "2026-11-20",
            "total": 87.2,
            "extraction": {"engine": "fake-llm", "confidence": 0.9},
        }
        return LLMResponse(tool_calls=(ToolCall("c1", "validate_invoice", {"invoice": invoice}),))


def _steps(trace: list[dict[str, Any]], action: str) -> list[dict[str, Any]]:
    return [s for s in trace if s["action"] == action]


def test_crop_retry_corrects_an_unsupported_field_with_vision() -> None:
    llm = CropAwareLLM("058", {"invoice_number": "9518"})
    agent = InvoiceAgent(
        FakeOCR(_regions(number_text="?5l8", number_conf=0.2)),
        FakeHTR("9518"),
        llm_client=llm,
        vision=True,
        cross_check=True,
    )
    invoice, trace = agent.run(_page(800, 400))

    assert invoice["invoice_number"] == "9518"
    assert invoice["extraction"]["needs_review"] is False
    assert len(llm.calls) == 2, "exactamente 1 llamada extra (el reintento)"

    crop_messages = llm.calls[1]
    assert "verificador" in crop_messages[0]["content"]
    parts = crop_messages[1]["content"]
    request = json.loads(parts[0]["text"])
    assert request["fields"][0]["field"] == "invoice_number"
    assert request["fields"][0]["current_value"] == "058"
    images = [p for p in parts if p["type"] == "image_url"]
    assert len(images) == 1
    sent = Image.open(io.BytesIO(base64.b64decode(images[0]["image_url"]["url"].split(",")[1])))

    retry = _steps(trace, "crop_retry")
    assert len(retry) == 1
    crop = retry[0]["crops"][0]
    x1, y1, x2, y2 = crop["bbox"]
    assert 0 <= x1 < x2 <= 800 and 0 <= y1 < y2 <= 400
    assert set(crop["region_ids"]) == {"r0", "r1"}, "etiqueta + valor del mismo renglon"
    assert sent.width > (x2 - x1), "el recorte se envia ampliado"
    assert retry[0]["applied"] == {"invoice_number": "9518"}
    assert retry[0]["htr_texts"] == {"invoice_number": "9518"}

    checks = _steps(trace, "cross_check")
    assert [c["all_supported"] for c in checks] == [False, True]
    assert checks[-1]["after_crop_retry"] == 1
    assert "base64" not in json.dumps(trace)


def test_crop_retry_keeps_needs_review_when_the_conflict_persists() -> None:
    llm = CropAwareLLM("058", {"invoice_number": "9518"})
    agent = InvoiceAgent(
        FakeOCR(_regions(number_text="?5l8", number_conf=0.2)),
        FakeHTR("ilegible"),
        llm_client=llm,
        vision=True,
        cross_check=True,
    )
    invoice, trace = agent.run(_page(800, 400))

    assert invoice["invoice_number"] == "058", "sin respaldo no se aplica la correccion"
    assert invoice["extraction"]["needs_review"] is True
    retry = _steps(trace, "crop_retry")[0]
    assert retry["applied"] == {}
    assert retry["rejected"] == {"invoice_number": "9518"}
    assert _steps(trace, "cross_check")[-1]["unsupported"] == ["invoice_number"]
    assert len(llm.calls) == 2, "maximo 1 reintento"


def test_crop_retry_with_htr_only_confirms_the_llm_value_without_vision() -> None:
    llm = CropAwareLLM("9518")
    agent = InvoiceAgent(
        FakeOCR(_regions(number_text="?5l8", number_conf=0.2)),
        FakeHTR("9518"),
        llm_client=llm,
        cross_check=True,
    )
    invoice, trace = agent.run(_page(800, 400))

    assert len(llm.calls) == 1, "sin vision no se envian recortes al LLM"
    assert invoice["extraction"]["needs_review"] is False
    retry = _steps(trace, "crop_retry")[0]
    assert retry["llm_used"] is False
    assert retry["htr_texts"] == {"invoice_number": "9518"}


def test_crop_retry_failures_never_silence_the_review() -> None:
    class BrokenHTR(FakeHTR):
        def recognize(self, image: Any) -> Recognition:
            raise RuntimeError("motor caido")

    class BrokenCropLLM(CropAwareLLM):
        def chat(self, messages: Sequence[Mapping[str, Any]], tools: Any = None) -> LLMResponse:
            if tools is None:
                raise TimeoutError("sin respuesta")
            return super().chat(messages, tools)

    agent = InvoiceAgent(
        FakeOCR(_regions(number_text="?5l8", number_conf=0.2)),
        BrokenHTR("x"),
        llm_client=BrokenCropLLM("058"),
        vision=True,
        cross_check=True,
    )
    invoice, trace = agent.run(_page(800, 400))
    assert invoice["extraction"]["needs_review"] is True
    retry = _steps(trace, "crop_retry")[0]
    assert retry["errors"] == ["htr:invoice_number:RuntimeError", "llm:TimeoutError"]


def test_crop_retry_can_be_disabled() -> None:
    llm = CropAwareLLM("058", {"invoice_number": "9518"})
    agent = InvoiceAgent(
        FakeOCR(_regions(number_text="?5l8", number_conf=0.2)),
        FakeHTR("9518"),
        llm_client=llm,
        vision=True,
        cross_check=True,
        max_crop_retries=0,
    )
    invoice, trace = agent.run(_page(800, 400))
    assert invoice["extraction"]["needs_review"] is True
    assert not _steps(trace, "crop_retry")
    assert len(llm.calls) == 1


def test_crop_retry_needs_cross_check_and_defaults_to_one() -> None:
    from invoice_agent.agent.agent import DEFAULT_MAX_CROP_RETRIES

    assert DEFAULT_MAX_CROP_RETRIES == 1
    llm = CropAwareLLM("058", {"invoice_number": "9518"})
    agent = InvoiceAgent(FakeOCR(_regions()), FakeHTR("9518"), llm_client=llm, vision=True)
    _, trace = agent.run(_page(800, 400))
    assert not _steps(trace, "crop_retry")
    assert len(llm.calls) == 1


@pytest.mark.parametrize("bad", [-1, 4, True, 1.5, "1"])
def test_max_crop_retries_is_validated(bad: Any) -> None:
    with pytest.raises(ValueError, match="max_crop_retries"):
        InvoiceAgent(FakeOCR([]), FakeHTR("x"), max_crop_retries=bad)


# La identidad del documento viaja en el color de fondo de la imagen.
_SHADES = {255: ("?5l8", "9518"), 200: ("?7l7", "7717")}
_FIXES = {ocr: real for ocr, real in _SHADES.values()}


class _PixelOCR:
    def detect_and_recognize(self, image: Any) -> list[TextRegion]:
        ocr_text, _ = _SHADES[image.getpixel((0, 0))[0]]
        return _regions(number_text=ocr_text, number_conf=0.2)

    def recognize(self, image: Any) -> Recognition:
        return Recognition("", 0.0, "fake", 1.0)


class _PixelHTR:
    def recognize(self, image: Any) -> Recognition:
        return Recognition(_SHADES[image.getpixel((0, 0))[0]][1], 0.9, "fake-e01", 1.0)


class _StatelessLLM:
    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Any = None) -> LLMResponse:
        content = messages[1]["content"]
        if tools is None:
            request = json.loads(content[0]["text"])["fields"][0]
            fixed = _FIXES[request["ocr_text"].split()[-1]]
            return LLMResponse(content=json.dumps({"invoice_number": fixed}))
        invoice = {
            "document_id": json.loads(content[0]["text"])["document_id"],
            "invoice_number": "000",
            "issue_date": "2026-11-20",
            "total": 87.2,
        }
        return LLMResponse(tool_calls=(ToolCall("c1", "validate_invoice", {"invoice": invoice}),))


def test_crop_retry_is_thread_safe_and_keeps_no_per_invoice_state() -> None:
    import threading

    agent = InvoiceAgent(
        _PixelOCR(), _PixelHTR(), llm_client=_StatelessLLM(), vision=True, cross_check=True
    )
    before = dict(vars(agent))
    results: dict[str, tuple[dict[str, Any], int]] = {}

    def work(index: int) -> None:
        shade = 255 if index % 2 == 0 else 200
        page = Image.new("RGB", (800, 400), (shade, shade, shade))
        invoice, _ = agent.run(page, document_id=f"d{index}")
        results[f"d{index}"] = (invoice, shade)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(results) == 8
    for invoice, shade in results.values():
        assert invoice["invoice_number"] == _SHADES[shade][1]
        assert invoice["extraction"]["needs_review"] is False
    after = vars(agent)
    assert after.keys() == before.keys()
    assert all(after[k] is before[k] or after[k] == before[k] for k in before)


# --- Helper de recorte ------------------------------------------------------------------------


def test_expand_bbox_adds_margin_and_clamps_inside_the_image() -> None:
    from invoice_agent.agent.crop import expand_bbox

    assert expand_bbox((100, 100, 200, 130), 1000, 1000) == (89, 89, 211, 141)
    assert expand_bbox((-50, -20, 2000, 900), 640, 480) == (0, 0, 640, 480)
    x1, y1, x2, y2 = expand_bbox((639.5, 479.5, 700, 500), 640, 480)
    assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480
    with pytest.raises(ValueError):
        expand_bbox((0, 0, float("nan"), 1), 10, 10)


def test_locate_field_regions_picks_label_and_value_on_the_same_row() -> None:
    from invoice_agent.agent.crop import locate_field_regions, plan_field_crop

    regions = _regions(number_text="?5l8")
    found = locate_field_regions("invoice_number", "058", regions)
    assert {r.region_id for r in found} == {"r0", "r1"}
    assert [r.region_id for r in locate_field_regions("total", 87.2, regions)] == ["r3"]
    dates = locate_field_regions("issue_date", "2026-11-20", regions)
    assert [r.region_id for r in dates] == ["r2"]
    blank = [TextRegion("a", (0, 0, 5, 5), "", 0.1, "fake")]
    assert locate_field_regions("invoice_number", "X", blank) == []
    assert plan_field_crop("vendor", "x", regions, 800, 400) is None
    broken = [TextRegion("n", (0, 0, float("nan"), 10), "Invoice No: 9518", 0.9, "fake")]
    assert locate_field_regions("invoice_number", "9518", broken) == []


def test_upscale_crop_enlarges_small_crops_up_to_4x() -> None:
    from invoice_agent.agent.crop import upscale_crop

    assert upscale_crop(Image.new("RGB", (100, 20)), target_side=1024).size == (400, 80)
    assert upscale_crop(Image.new("RGB", (512, 40)), target_side=1024).size == (1024, 80)
    big = Image.new("RGB", (2000, 100))
    assert upscale_crop(big, target_side=1024) is big
