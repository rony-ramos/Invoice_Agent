"""Aplicacion web de Invoice Agent: Gradio montado sobre FastAPI.

Modulariza la logica probada en `notebooks/04_demo_gradio.ipynb`:

- Pestana 1 (Extraccion): OCR (RapidOCR) + TrOCR-E02 o TrOCR-E01 (a eleccion) + LLM Foundry
  opcional, imagen anotada, resumen, tabla por region, `invoice.json`, validacion, traza y
  revision humana.
- Pestana 2 (Transferencia HTR): TrOCR-E00 frente a TrOCR-E01 y TrOCR-E02 sobre una linea
  manuscrita, con CER/WER si se indica la referencia.

Los motores pesados se crean de forma perezosa y thread-safe al primer uso: la Pestana 1 solo
crea el modelo HTR elegido y `TrOCR-E00` solo se crea si se usa la Pestana 2. `GET /healthz`
responde sin tocar ningun motor.

Toda la logica de negocio (`WebApp`) es independiente de Gradio y se prueba offline; Gradio
y FastAPI se importan solo en `build_demo` / `create_asgi_app`.
"""

from __future__ import annotations

import copy
import gc
import html
import inspect
import json
import logging
import os
import random
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from invoice_agent.agent.agent import InvoiceAgent
from invoice_agent.agent.engines import Recognition, load_document_image
from invoice_agent.agent.image_quality import DEFAULT_BLUR_THRESHOLD, assess_image_quality
from invoice_agent.agent.policy import RoutingPolicy
from invoice_agent.agent.validate import (
    DEFAULT_FISCAL_PROFILE,
    FISCAL_PROFILES,
    normalize_fiscal_profile,
    validate_invoice,
)
from invoice_agent.evaluation.metrics import cer, wer
from invoice_agent.web.annotations import AnnotationError, AnnotationStore
from invoice_agent.web.config import HTR_MODELS, WebAppConfig
from invoice_agent.web.samples import (
    DATASET_LABEL,
    DEGRADATION_LABELS,
    SampleError,
    SampleRepository,
    invoice_sample_choices,
    line_sample_choices,
)

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_FILE_SIZE_LABEL = "10mb"
# Limite de pixeles al decodificar (proteccion contra decompression bombs y memoria).
MAX_DOCUMENT_PIXELS = 40_000_000
# Lado maximo procesado: las fotos de movil (4000+ px) solo encarecen el OCR en CPU.
MAX_DOCUMENT_SIDE = 2400
HTR_NUM_BEAMS = 4
HTR_MAX_NEW_TOKENS = 128

REGION_COLORS: dict[str, tuple[int, int, int]] = {
    "ocr": (31, 119, 180),
    "e01": (44, 160, 44),
    "e02": (148, 103, 189),
    "e00": (255, 127, 14),
}
HTR_LABELS: dict[str, str] = {
    "e00": "E00 — TrOCR-base",
    "e01": "E01 — TrOCR-E01 (CATMuS-es)",
    "e02": "E02 — TrOCR-E02 (facturas-es)",
}
REGION_HEADERS = ["region", "motor", "motivo", "texto", "confianza"]
HTR_HEADERS = ["modelo", "transcripcion", "confianza", "latencia ms", "CER", "WER"]

PII_WARNING_MD = (
    "> ⚠️ **No subas facturas reales ni documentos con datos personales (PII).** "
    "Demo académica: usa la factura ficticia o documentos inventados. Con el LLM Foundry "
    "activo y la visión habilitada (`LLM_VISION`, activa por defecto) se envían al deployment "
    "de Azure AI Foundry **tanto el texto reconocido como la imagen de la página** (y, si hay "
    "que confirmar un campo clave, un recorte ampliado de esa imagen); con `LLM_VISION=false` "
    "solo se envía el texto."
)


BLUR_WARNING_MD = (
    "⚠️ **La imagen parece borrosa o desenfocada** (nitidez {sharpness:.1f} < umbral "
    "{threshold:.0f}). Se procesa igualmente, pero revisa con cuidado los campos o vuelve a "
    "tomar la foto con buena luz, enfocada y sin movimiento."
)


class UserFacingError(Exception):
    """Error esperado de entrada del usuario; el mensaje se muestra tal cual en la UI."""


# --- Presentacion (HTML seguro: todo texto del documento pasa por html.escape) -----------

REGION_LEGEND: tuple[tuple[str, str], ...] = (
    ("ocr", "RapidOCR"),
    ("e01", "TrOCR-E01"),
    ("e02", "TrOCR-E02"),
    ("e00", "TrOCR-E00"),
)
KEY_FIELDS: tuple[tuple[str, str], ...] = (
    ("invoice_number", "N.º Comprobante"),
    ("issue_date", "Fecha de emisión"),
    ("total", "Total"),
)
TOTAL_TOLERANCE = 0.01

APP_CSS = """
.ia-header h1 {margin: 0; font-size: 1.65rem; font-weight: 700; letter-spacing: -0.01em;}
.ia-header p {margin: .2rem 0 0; color: var(--body-text-color-subdued);}
.ia-badges {display: flex; flex-wrap: wrap; gap: .45rem; margin-top: .7rem;}
.ia-badge {display: inline-flex; align-items: center; gap: .35rem; padding: .22rem .65rem;
  border-radius: 999px; font-size: .8rem; line-height: 1.3;
  border: 1px solid var(--border-color-primary); background: var(--background-fill-secondary);
  color: var(--body-text-color);}
.ia-badge b {font-weight: 600;}
.ia-pii {border-left: 4px solid #d97706; background: rgba(217, 119, 6, .08);
  border-radius: 8px; padding: .1rem .8rem;}
.ia-pii blockquote {border: 0; margin: .4rem 0; padding: 0;}
.ia-step {font-weight: 600; margin: .25rem 0 0;}
.ia-kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: .7rem;}
.ia-kpi {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: .75rem .9rem;
  background: var(--block-background-fill); display: flex; flex-direction: column; gap: .2rem;
  min-width: 0;}
.ia-kpi-label {font-size: .72rem; text-transform: uppercase; letter-spacing: .05em;
  color: var(--body-text-color-subdued);}
.ia-kpi-value {font-size: 1.22rem; font-weight: 650; overflow-wrap: anywhere;
  font-variant-numeric: tabular-nums; color: var(--body-text-color);}
.ia-kpi-note {font-size: .78rem; color: var(--body-text-color-subdued); overflow-wrap: anywhere;}
.ia-kpi-note.ia-ok {color: #15803d;}
.ia-kpi-note.ia-warn {color: #b45309;}
.dark .ia-kpi-note.ia-ok {color: #4ade80;}
.dark .ia-kpi-note.ia-warn {color: #fbbf24;}
.ia-kpi.ia-state-ok {border-color: rgba(22, 163, 74, .55); background: rgba(22, 163, 74, .09);}
.ia-kpi.ia-state-warn {border-color: rgba(217, 119, 6, .6); background: rgba(217, 119, 6, .09);}
.ia-gt {border: 1px dashed var(--border-color-primary); border-radius: 12px; padding: .7rem .9rem;
  background: var(--background-fill-secondary); font-size: .88rem;}
.ia-gt-title {font-weight: 600; margin-bottom: .4rem;}
.ia-gt dl {display: grid; grid-template-columns: max-content 1fr; gap: .15rem .8rem; margin: 0;}
.ia-gt dt {color: var(--body-text-color-subdued);}
.ia-gt dd {margin: 0; font-variant-numeric: tabular-nums; overflow-wrap: anywhere;}
.ia-muted {color: var(--body-text-color-subdued); font-size: .88rem;}
.ia-legend {display: flex; flex-wrap: wrap; gap: .5rem 1rem; font-size: .84rem;
  margin: .1rem 0 .3rem;}
.ia-legend span {display: inline-flex; align-items: center; gap: .35rem;}
.ia-swatch {width: .85rem; height: .85rem; border-radius: 3px; display: inline-block;}
"""


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _rgb_hex(color: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*color)


def region_legend_html() -> str:
    """Leyenda de colores de la imagen anotada (mismos colores que `draw_regions`)."""
    items = "".join(
        f'<span><i class="ia-swatch" style="background:{_rgb_hex(REGION_COLORS[key])}"></i>'
        f"{_esc(label)}</span>"
        for key, label in REGION_LEGEND
    )
    return f'<div class="ia-legend" aria-label="Leyenda de motores">{items}</div>'


def _norm_number(value: Any) -> str:
    return "".join(str(value or "").split()).upper()


def _as_amount(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def compare_with_expected(
    invoice: Mapping[str, Any] | None, expected: Mapping[str, Any] | None
) -> dict[str, bool]:
    """Coincidencia campo a campo con el ground truth (solo campos con valor esperado)."""
    if not expected:
        return {}
    invoice = invoice or {}
    result: dict[str, bool] = {}
    if expected.get("invoice_number"):
        result["invoice_number"] = _norm_number(invoice.get("invoice_number")) == _norm_number(
            expected["invoice_number"]
        )
    if expected.get("issue_date"):
        result["issue_date"] = str(invoice.get("issue_date") or "").strip() == str(
            expected["issue_date"]
        )
    want = _as_amount(expected.get("total"))
    if want is not None:
        got = _as_amount(invoice.get("total"))
        result["total"] = got is not None and abs(got - want) <= TOTAL_TOLERANCE
    return result


def _display_value(field_name: str, value: Any, currency: Any = None) -> str:
    if value is None or value == "":
        return "—"
    if field_name == "total":
        amount = _as_amount(value)
        text = f"{amount:,.2f}" if amount is not None else str(value)
        return f"{text} {currency}".strip() if currency else text
    return str(value)


def is_auto_accepted(
    invoice: Mapping[str, Any] | None, validation: Mapping[str, Any] | None
) -> bool:
    """Auto-aceptada solo si es valida y ni el agente ni la validacion piden revision."""
    if not invoice or not validation:
        return False
    extraction = invoice.get("extraction") or {}
    return bool(
        validation.get("valid")
        and not validation.get("needs_review")
        and not (isinstance(extraction, Mapping) and extraction.get("needs_review"))
    )


def render_kpi_cards(
    invoice: Mapping[str, Any] | None,
    validation: Mapping[str, Any] | None,
    expected: Mapping[str, Any] | None = None,
) -> str:
    """Tarjetas KPI (comprobante, fecha, total, estado) con comparacion opcional al esperado."""
    pending = invoice is None
    invoice = invoice or {}
    matches = compare_with_expected(invoice, expected) if not pending else {}
    cards: list[str] = []
    for name, label in KEY_FIELDS:
        value = _display_value(name, invoice.get(name), invoice.get("currency"))
        note = ""
        if name in matches and expected is not None:
            if matches[name]:
                note = '<span class="ia-kpi-note ia-ok">✅ coincide con el dataset</span>'
            else:
                want = _display_value(name, expected.get(name), expected.get("currency"))
                note = f'<span class="ia-kpi-note ia-warn">⚠️ esperado: {_esc(want)}</span>'
        cards.append(
            f'<div class="ia-kpi"><span class="ia-kpi-label">{_esc(label)}</span>'
            f'<span class="ia-kpi-value">{_esc(value)}</span>{note}</div>'
        )
    if pending:
        state_cls, state, hint = "", "Pendiente", "Carga un documento y pulsa «Analizar factura»."
    elif is_auto_accepted(invoice, validation):
        state_cls, state, hint = "ia-state-ok", "✅ Auto-aceptada", "Validación sin errores."
    else:
        state_cls, state = "ia-state-warn", "⚠️ Revisión humana"
        hint = "Corrige los campos abajo y guarda la anotación."
    if matches:
        hint += f" Coincidencias con el dataset: {sum(matches.values())}/{len(matches)}."
    cards.append(
        f'<div class="ia-kpi {state_cls}"><span class="ia-kpi-label">Estado</span>'
        f'<span class="ia-kpi-value">{_esc(state)}</span>'
        f'<span class="ia-kpi-note">{_esc(hint)}</span></div>'
    )
    return f'<div class="ia-kpis">{"".join(cards)}</div>'


EXPECTED_PLACEHOLDER_HTML = (
    '<div class="ia-muted">Carga una plantilla del dataset para ver aquí sus valores '
    "esperados (ground truth) y compararlos con la extracción.</div>"
)


def render_expected_card(metadata: Mapping[str, Any] | None) -> str:
    """Cuadro compacto con los valores esperados (ground truth) de una plantilla."""
    if not metadata:
        return EXPECTED_PLACEHOLDER_HTML
    rows = [
        ("N.º", _display_value("invoice_number", metadata.get("invoice_number"))),
        ("Fecha", _display_value("issue_date", metadata.get("issue_date"))),
        ("Total", _display_value("total", metadata.get("total"), metadata.get("currency"))),
        (
            "Origen",
            f"{metadata.get('country_name', '')} · "
            f"{DEGRADATION_LABELS.get(str(metadata.get('degradation')), '')} · "
            f"{metadata.get('template', '')} · escritor {metadata.get('writer', '')}",
        ),
        ("Perfil fiscal", str(metadata.get("fiscal_profile") or "GEN")),
    ]
    body = "".join(f"<dt>{_esc(k)}</dt><dd>{_esc(v)}</dd>" for k, v in rows)
    title = f"🎯 Valores esperados · {metadata.get('invoice_id', '')}"
    return f'<div class="ia-gt"><div class="ia-gt-title">{_esc(title)}</div><dl>{body}</dl></div>'


def render_status_bar(config: WebAppConfig, dataset_label: str = DATASET_LABEL) -> str:
    """Barra compacta: modelo HTR, ruta LLM, modo Storage y origen de las plantillas."""
    if config.foundry_configured:
        llm = "LLM Foundry + visión" if config.llm_vision else "LLM Foundry (solo texto)"
        llm_icon = "🤖"
    else:
        llm, llm_icon = "Respaldo determinista", "🛟"
    storage = "Azure Blob" if config.storage_enabled else "solo-local"
    badges = (
        ("🧠", "HTR", f"TrOCR-{config.default_htr_model.upper()}"),
        (llm_icon, "Ruta", llm),
        ("🗄️", "Storage", storage),
        ("🗂️", "Plantillas", dataset_label),
    )
    items = "".join(
        f'<span class="ia-badge">{icon} <b>{_esc(name)}:</b> {_esc(value)}</span>'
        for icon, name, value in badges
    )
    return f'<div class="ia-badges">{items}</div>'


# --- Utilidades de imagen -----------------------------------------------------------------

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
)


def _load_font(size: int) -> Any:
    """Fuente TrueType del sistema; si no hay, la de Pillow (escalable desde Pillow 10.1)."""
    from PIL import ImageFont

    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def make_fictitious_invoice(seed: int = 42) -> Any:
    """Factura ficticia en espanol (datos inventados, sin PII) con campos 'manuscritos'.

    Los campos clave simulan escritura a mano (tinta azul, leve rotacion) para que la
    politica de ruteo pueda enviarlos a TrOCR-E01. Es determinista para un `seed` dado.
    """
    from PIL import Image, ImageDraw

    rng = random.Random(seed)  # noqa: S311 (variacion visual, no criptografica)
    img = Image.new("RGB", (1100, 860), "white")
    draw = ImageDraw.Draw(img)

    def printed(text: str, xy: tuple[int, int], size: int = 24) -> None:
        draw.text(xy, text, font=_load_font(size), fill="black")

    def hand(text: str, xy: tuple[int, int], size: int = 30) -> None:
        font = _load_font(size)
        left, top, right, bottom = font.getbbox(text)
        patch = Image.new("RGBA", (right - left + 16, bottom - top + 16), (0, 0, 0, 0))
        ImageDraw.Draw(patch).text((8 - left, 8 - top), text, font=font, fill=(20, 30, 120, 255))
        patch = patch.rotate(rng.uniform(-2.5, 2.5), expand=True, resample=Image.BICUBIC)
        img.paste(patch, xy, patch)

    printed("FACTURA (FICTICIA - DEMO)", (40, 30), size=44)
    printed("Emisor: Ferreteria Demo S.A.C. (dato ficticio)  RUC: 00000000000", (40, 100))
    printed("Cliente: Cliente de prueba", (40, 140))
    printed("Factura Nro.:", (40, 200))
    hand("F001-000123", (210, 190))
    printed("Fecha de emisión:", (520, 200))
    hand("20/11/2026", (760, 190))
    printed("Moneda:", (40, 250))
    hand("PEN", (150, 240))
    for label, x in (("Descripción", 40), ("Cant.", 465), ("P. unit.", 585), ("Importe", 755)):
        printed(label, (x, 320))
    draw.line((40, 355, 1060, 355), fill="black", width=2)
    items = (
        ("Clavos 2 pulg. (caja)", "2", "12.50", "25.00"),
        ("Pintura látex 1 gal", "1", "48.90", "48.90"),
    )
    for i, (desc, qty, unit, amount) in enumerate(items):
        y = 375 + 60 * i
        hand(desc, (40, y))
        hand(qty, (470, y))
        hand(unit, (590, y))
        hand(amount, (760, y))
    for i, (label, value) in enumerate(
        (("Subtotal:", "73.90"), ("IGV 18%:", "13.30"), ("Importe total:", "87.20"))
    ):
        printed(label, (520, 560 + 55 * i))
        hand(value, (760, 550 + 55 * i))
    printed(
        "Documento sintético generado para la demo. Sin datos personales reales.",
        (40, 800),
        size=18,
    )
    return img


def _limit_size(image: Any, max_side: int = MAX_DOCUMENT_SIDE) -> Any:
    if max(image.width, image.height) <= max_side:
        return image
    resized = image.copy()
    resized.thumbnail((max_side, max_side))
    return resized


def regions_from_trace(
    trace: Sequence[Mapping[str, Any]],
    e01_calls: Sequence[Recognition] = (),
    threshold: float = 0.75,
    *,
    primary_label: str = "e01",
) -> list[dict[str, Any]]:
    """Motor final y motivo por region a partir de la traza del agente.

    Las relecturas pedidas por el LLM se leen de la traza (`tool:read_handwritten`); las del
    respaldo determinista se emparejan con las ultimas llamadas registradas del HTR ajustado.
    `primary_label` es el modelo que ocupa el puesto `e01` del agente (`e01` o `e02`).
    """
    ocr_step = next((s for s in trace if s.get("action") == "ocr_document"), {})
    regions: dict[str, dict[str, Any]] = {}
    for raw in ocr_step.get("regions") or []:
        if not isinstance(raw, Mapping) or "region_id" not in raw:
            continue
        bbox = raw.get("bbox") or [0, 0, 0, 0]
        text = str(raw.get("text") or "")
        try:
            conf = float(raw.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        if not text.strip():
            reason = "OCR sin texto; no se releyó"
        elif conf >= threshold:
            reason = f"OCR aceptado (conf {conf:.2f} >= {threshold})"
        else:
            reason = f"OCR bajo el umbral (conf {conf:.2f}); no se releyó"
        regions[str(raw["region_id"])] = {
            "region_id": str(raw["region_id"]),
            "bbox": [float(c) for c in bbox][:4],
            "motor": "ocr",
            "motivo": reason,
            "texto": text,
            "confianza": conf,
            "conf_ocr": conf,
        }

    for step in trace:
        action = step.get("action")
        result = step.get("result") or {}
        if action == "tool:read_handwritten" and isinstance(result, Mapping) and result.get("ok"):
            model = (step.get("arguments") or {}).get("model", "e01")
            motor = "e00" if model == "base" else primary_label
            for res in result.get("results") or []:
                reg = regions.get(str(res.get("region_id")))
                if reg is not None:
                    reg.update(
                        motor=motor,
                        motivo=f"LLM pidió relectura {motor} (conf OCR {reg['conf_ocr']:.2f})",
                        texto=str(res.get("text") or ""),
                        confianza=float(res.get("confidence", 0.0)),
                    )
        elif action == "deterministic_fallback" and step.get("reread_count"):
            ids = list(step.get("reread_region_ids") or [])[: int(step["reread_count"])]
            recs = list(e01_calls)[-len(ids) :] if ids and len(e01_calls) >= len(ids) else []
            for rid, rec in zip(ids, recs, strict=False):
                reg = regions.get(str(rid))
                if reg is not None:
                    reg.update(
                        motor=primary_label,
                        motivo=f"política: conf OCR {reg['conf_ocr']:.2f} < {threshold} o vacío",
                        texto=rec.text,
                        confianza=float(rec.confidence),
                    )
    # Orden de lectura: renglones por centro vertical (franjas de 30 px) y luego por x.
    return sorted(
        regions.values(),
        key=lambda r: (round((r["bbox"][1] + r["bbox"][3]) / 60), r["bbox"][0]),
    )


def draw_regions(image: Any, regions: Sequence[Mapping[str, Any]]) -> Any:
    """Copia de `image` con una caja por region coloreada segun el motor (ocr/e01/e02/e00)."""
    from PIL import ImageDraw

    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    font = _load_font(14)
    for r in regions:
        try:
            x1, y1, x2, y2 = (float(c) for c in r["bbox"])
        except (KeyError, TypeError, ValueError):
            continue
        box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        color = REGION_COLORS.get(str(r.get("motor")), (128, 128, 128))
        draw.rectangle(box, outline=color, width=3)
        draw.text(
            (box[0] + 2, max(box[1] - 16, 0)), str(r.get("region_id", "")), fill=color, font=font
        )
    return out


class RecordingEngine:
    """Envuelve un motor y guarda cada `Recognition` (una instancia por peticion)."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[Recognition] = []

    def recognize(self, image: Any) -> Recognition:
        rec = self.inner.recognize(image)
        if not isinstance(rec, Recognition):
            raise TypeError("recognize() debe devolver Recognition")
        self.calls.append(rec)
        return rec

    def detect_and_recognize(self, image: Any) -> Any:
        return self.inner.detect_and_recognize(image)


# --- Motores perezosos ---------------------------------------------------------------------


def _default_ocr_factory(config: WebAppConfig) -> Any:
    from invoice_agent.agent.engines import PaddleEngine

    return PaddleEngine(backend="auto", lang="es")


def _default_trocr_factory(model_id: str, revision: str | None) -> Any:
    from invoice_agent.agent.engines import TrOCREngine

    return TrOCREngine(
        model_id,
        revision=revision,
        num_beams=HTR_NUM_BEAMS,
        max_new_tokens=HTR_MAX_NEW_TOKENS,
    )


def _default_llm_factory(config: WebAppConfig) -> Any:
    if not config.foundry_configured:
        return None
    from invoice_agent.agent.llm import FoundryLLMClient

    return FoundryLLMClient()


def _ensure_no_remote_code(engine: Any, label: str) -> Any:
    if getattr(engine, "trust_remote_code", False) is not False:
        raise RuntimeError(f"{label} debe usar trust_remote_code=False")
    return engine


class _LazySlot:
    """Valor creado una sola vez al primer `get()`, protegido por su propio lock."""

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._factory = factory
        self._lock = threading.Lock()
        self._value: Any = None
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def get(self) -> Any:
        if self._loaded:
            return self._value
        with self._lock:
            if not self._loaded:
                self._value = self._factory()
                self._loaded = True
        return self._value

    def clear(self) -> None:
        """Libera la referencia en memoria para poder recargar el slot mas tarde."""
        with self._lock:
            self._value = None
            self._loaded = False


class EngineRegistry:
    """Crea los motores al primer uso (thread-safe), cada uno en su propio slot perezoso.

    E01 y E02 solo se crean si se eligen (Pestana 1) o se comparan (Pestana 2); E00 solo en la
    Pestana 2. Mantiene como maximo `max_loaded_htr` modelos TrOCR residentes en RAM para
    evitar picos OOM en contenedores de 8 GiB.
    """

    def __init__(
        self,
        config: WebAppConfig,
        *,
        ocr_factory: Callable[[WebAppConfig], Any] | None = None,
        trocr_factory: Callable[[str, str | None], Any] | None = None,
        llm_factory: Callable[[WebAppConfig], Any] | None = None,
        max_loaded_htr: int = 2,
    ) -> None:
        if max_loaded_htr < 1:
            raise ValueError("max_loaded_htr debe ser >= 1")
        self.config = config
        self._max_loaded_htr = max_loaded_htr
        ocr_factory = ocr_factory or _default_ocr_factory
        trocr_factory = trocr_factory or _default_trocr_factory
        llm_factory = llm_factory or _default_llm_factory
        self.llm_error: str | None = None
        self._htr_lock = threading.Lock()
        self._htr_lru: list[str] = []

        def make_llm() -> Any:
            try:
                return llm_factory(config)
            except Exception as exc:  # configuracion incompleta: respaldo determinista
                self.llm_error = type(exc).__name__
                logger.warning("LLM Foundry no disponible (%s); se usa el respaldo", self.llm_error)
                return None

        self._ocr = _LazySlot(lambda: ocr_factory(config))
        self._e01 = _LazySlot(
            lambda: _ensure_no_remote_code(
                trocr_factory(config.hf_hub_repo, config.e01_revision), "TrOCR-E01"
            )
        )
        self._e02 = _LazySlot(
            lambda: _ensure_no_remote_code(
                trocr_factory(config.e02_hub_repo, config.e02_revision), "TrOCR-E02"
            )
        )
        self._e00 = _LazySlot(
            lambda: _ensure_no_remote_code(
                trocr_factory(config.e00_model_id, config.e00_revision), "TrOCR-E00"
            )
        )
        self._htr_slots: dict[str, _LazySlot] = {
            "e00": self._e00,
            "e01": self._e01,
            "e02": self._e02,
        }
        self._llm = _LazySlot(make_llm)

    def ocr(self) -> Any:
        return self._ocr.get()

    def e01(self) -> Any:
        return self.htr("e01")

    def e02(self) -> Any:
        return self.htr("e02")

    def e00(self) -> Any:
        return self.htr("e00")

    def htr(self, model: str) -> Any:
        """Motor HTR por nombre (`e00`, `e01` o `e02`); crea solo ese y acota los residentes."""
        if model not in self._htr_slots:
            raise ValueError(f"modelo HTR desconocido: {model!r}")
        with self._htr_lock:
            slot = self._htr_slots[model]
            if slot.loaded:
                if model in self._htr_lru:
                    self._htr_lru.remove(model)
                self._htr_lru.append(model)
                return slot.get()
            if len(self._htr_lru) >= self._max_loaded_htr:
                victim = next(
                    (name for name in self._htr_lru if name != self.config.default_htr_model),
                    self._htr_lru[0],
                )
                self._htr_lru.remove(victim)
                self._htr_slots[victim].clear()
                gc.collect()
            engine = slot.get()
            self._htr_lru.append(model)
            return engine

    def llm(self) -> Any:
        return self._llm.get()

    def status(self) -> dict[str, bool]:
        """Que motores estan creados (sin crear ninguno)."""
        return {
            "ocr": self._ocr.loaded,
            "e01": self._e01.loaded,
            "e02": self._e02.loaded,
            "e00": self._e00.loaded,
            "llm": self._llm.loaded,
        }


# --- Logica de la app (sin Gradio) ---------------------------------------------------------


@dataclass
class DocumentResult:
    """Salida de la Pestana 1."""

    annotated_image: Any
    summary_md: str
    region_rows: list[list[Any]]
    invoice: dict[str, Any]
    validation: dict[str, Any]
    trace: list[dict[str, Any]]
    route: str
    fallback_reason: str | None
    latency_s: float
    review_defaults: dict[str, str] = field(default_factory=dict)
    cross_check: dict[str, Any] | None = None
    image_quality: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    kpi_html: str = ""
    ground_truth_match: dict[str, bool] = field(default_factory=dict)


@dataclass
class SampleSelection:
    """Plantilla del dataset cargada en la Pestana 1 (imagen + ground truth)."""

    image: Any
    expected: dict[str, Any]
    fiscal_profile: str
    expected_html: str


def _resolve_upload(file_value: Any) -> str | None:
    """Ruta de un `gr.File` (str, objeto con `.name`/`.path` o dict de Gradio)."""
    if file_value is None or file_value == "":
        return None
    if isinstance(file_value, (str, os.PathLike)):
        return os.fspath(file_value)
    if isinstance(file_value, Mapping):
        path = file_value.get("path") or file_value.get("name")
        return str(path) if path else None
    for attr in ("path", "name"):
        value = getattr(file_value, attr, None)
        if isinstance(value, str) and value:
            return value
    return None


def _format_total(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return ""
    return f"{float(value):.2f}"


class WebApp:
    """Fachada de la aplicacion: flujos de ambas pestanas y guardado de anotaciones."""

    def __init__(
        self,
        config: WebAppConfig,
        *,
        registry: EngineRegistry | None = None,
        annotation_store: AnnotationStore | None = None,
        samples: SampleRepository | None = None,
    ) -> None:
        self.config = config
        self.registry = registry or EngineRegistry(config)
        self.annotation_store = annotation_store or AnnotationStore.from_config(config)
        # Sin red al construir: las plantillas se descargan al pulsar «Cargar plantilla».
        self.samples = samples or SampleRepository.from_config(config)

    # -- cabecera --------------------------------------------------------------------

    def header_markdown(self) -> str:
        cfg = self.config
        return (
            "# Invoice Agent — extracción de facturas y recibos\n\n"
            f"{PII_WARNING_MD}\n\n"
            f"**Modo:** {cfg.llm_mode_label} · **OCR:** RapidOCR (PP-OCR ONNX) · "
            f"**Umbral de relectura HTR:** {cfg.policy_threshold}  \n"
            f"**HTR por defecto:** TrOCR-{cfg.default_htr_model.upper()}  \n"
            f"**TrOCR-E02:** `{cfg.e02_hub_repo}@{cfg.e02_revision[:12]}` · "
            f"**TrOCR-E01:** `{cfg.hf_hub_repo}@{cfg.e01_revision[:12]}` · "
            f"**TrOCR-E00:** `{cfg.e00_model_id}`"
            + (f"`@{cfg.e00_revision[:12]}`" if cfg.e00_revision else " (rama principal)")
            + f"  \n**Anotaciones:** {cfg.storage_mode_label}"
        )

    def header_html(self) -> str:
        """Titulo y barra de estado compacta (sin secretos ni GUIDs)."""
        return (
            '<div class="ia-header"><h1>🧾 Invoice Agent</h1>'
            "<p>Extracción agéntica de facturas y recibos con campos manuscritos · "
            "OCR + TrOCR + LLM con validación y revisión humana.</p>"
            f"{render_status_bar(self.config)}</div>"
        )

    def config_details_markdown(self) -> str:
        """Detalle tecnico (revisiones fijadas por SHA) para el acordeon «Acerca de»."""
        cfg = self.config
        e00_rev = f"@{cfg.e00_revision[:12]}" if cfg.e00_revision else " (rama principal)"
        return (
            f"**Modo:** {cfg.llm_mode_label} · **OCR:** RapidOCR (PP-OCR ONNX) · "
            f"**Umbral de relectura HTR:** {cfg.policy_threshold}  \n"
            f"**TrOCR-E02:** `{cfg.e02_hub_repo}@{cfg.e02_revision[:12]}` · "
            f"**TrOCR-E01:** `{cfg.hf_hub_repo}@{cfg.e01_revision[:12]}` · "
            f"**TrOCR-E00:** `{cfg.e00_model_id}{e00_rev}`  \n"
            f"**Plantillas ({DATASET_LABEL}):** `{self.samples.dataset_label}` "
            "(descarga perezosa en runtime, no incluidas en la imagen)  \n"
            f"**Anotaciones:** {cfg.storage_mode_label}"
        )

    # -- plantillas del dataset ----------------------------------------------------

    def load_sample_invoice(self, invoice_id: Any) -> SampleSelection:
        """Descarga (o lee de cache) una plantilla curada y su ground truth."""
        try:
            image, metadata = self.samples.load_invoice(invoice_id)
        except SampleError as exc:
            raise UserFacingError(str(exc)) from exc
        return SampleSelection(
            image=_limit_size(image),
            expected=metadata,
            fiscal_profile=self.resolve_fiscal_profile(metadata.get("fiscal_profile")),
            expected_html=render_expected_card(metadata),
        )

    def load_sample_line(self, key: Any) -> tuple[Any, str]:
        """Recorte manuscrito curado y su texto de referencia (Pestana 2)."""
        try:
            return self.samples.load_line(key)
        except SampleError as exc:
            raise UserFacingError(str(exc)) from exc

    @staticmethod
    def resolve_fiscal_profile(fiscal_profile: Any = None) -> str:
        """`GEN` | `PE` | `AR` elegido en la UI (`GEN` si no se indica)."""
        try:
            return normalize_fiscal_profile(fiscal_profile)
        except ValueError as exc:
            raise UserFacingError("Perfil fiscal no válido: elige GEN, PE o AR.") from exc

    def resolve_htr_model(self, htr_model: Any = None) -> str:
        """`e01`/`e02` elegido en la UI o el de `DEFAULT_HTR_MODEL` si no se indica."""
        if htr_model is None or (isinstance(htr_model, str) and not htr_model.strip()):
            return self.config.default_htr_model
        value = str(htr_model).strip().lower()
        if value not in HTR_MODELS:
            raise UserFacingError("Modelo HTR no válido: elige E02 o E01.")
        return value

    # -- entrada ---------------------------------------------------------------------

    def load_input(self, image: Any = None, file_value: Any = None) -> Any:
        """Imagen RGB a partir del archivo subido (prioridad) o de la imagen del visor."""
        path = _resolve_upload(file_value)
        source: Any
        if path:
            try:
                size = os.path.getsize(path)
            except OSError as exc:
                raise UserFacingError(
                    "No se pudo leer el archivo subido. Vuelve a subirlo."
                ) from exc
            if size == 0:
                raise UserFacingError("El archivo subido está vacío.")
            if size > MAX_UPLOAD_BYTES:
                raise UserFacingError("El archivo supera el límite de 10 MB.")
            source = path
        elif image is not None:
            source = image
        else:
            raise UserFacingError(
                "Sube una imagen o un PDF, carga una plantilla del dataset o pulsa "
                "«Factura ficticia (offline)»."
            )
        try:
            loaded = load_document_image(source, max_pixels=MAX_DOCUMENT_PIXELS)
        except Exception as exc:  # PIL/pypdfium2 lanzan tipos variados ante entradas rotas
            logger.info("entrada ilegible: %s", type(exc).__name__)
            raise UserFacingError(
                "No se pudo abrir el documento: la imagen está corrupta, el PDF no es válido "
                "o supera el tamaño permitido. Formatos: PNG, JPG, WEBP, TIFF o PDF (página 1)."
            ) from exc
        return _limit_size(loaded)

    # -- Pestana 1 -------------------------------------------------------------------

    def process_document(
        self,
        image: Any = None,
        file_value: Any = None,
        htr_model: Any = None,
        fiscal_profile: Any = DEFAULT_FISCAL_PROFILE,
        expected: Mapping[str, Any] | None = None,
    ) -> DocumentResult:
        """Ejecuta el agente. `expected` (ground truth de una plantilla) solo afecta a la UI."""
        htr_name = self.resolve_htr_model(htr_model)
        profile = self.resolve_fiscal_profile(fiscal_profile)
        document = self.load_input(image, file_value)
        # Aviso preventivo (no bloqueante) si la foto parece borrosa.
        quality = assess_image_quality(document, threshold=DEFAULT_BLUR_THRESHOLD)
        warnings: list[str] = []
        if quality["blurry"]:
            warnings.append(BLUR_WARNING_MD.format(**quality))
        ocr_engine = self.registry.ocr()
        # El modelo elegido ocupa el puesto `e01` (HTR ajustado) del agente.
        htr = RecordingEngine(self.registry.htr(htr_name))
        llm_client = self.registry.llm()
        agent = InvoiceAgent(
            ocr_engine,
            htr,
            htr_base_engine=None,  # E00 solo en la Pestana 2 (ahorra RAM y cold start)
            llm_client=llm_client,
            policy=RoutingPolicy(confidence_threshold=self.config.policy_threshold),
            vision=self.config.llm_vision,
            # Siempre en la web: un campo clave sin respaldo OCR/TrOCR va a revision humana.
            cross_check=True,
            fiscal_profile=profile,
        )
        start = time.perf_counter()
        invoice, trace = agent.run(document, document_id=f"web-{uuid.uuid4().hex[:12]}")
        latency_s = time.perf_counter() - start
        trace.insert(0, {"step": 0, "action": "image_quality", **quality, "warnings": warnings})

        validation = validate_invoice(invoice, fiscal_profile=profile).to_dict()
        regions = regions_from_trace(
            trace, htr.calls, self.config.policy_threshold, primary_label=htr_name
        )
        used_llm = any(s.get("action") == "llm_turn" for s in trace)
        fallback = next(
            (s.get("reason") for s in trace if s.get("action") == "deterministic_fallback"), None
        )
        if llm_client is None and self.registry.llm_error:
            fallback = f"llm_init_error:{self.registry.llm_error}"
        used_vision = any(s.get("action") == "vision_input" for s in trace)
        if used_llm and not fallback:
            route = "LLM Foundry con herramientas" + (" + visión" if used_vision else "")
        else:
            route = "respaldo determinista"
        # La ultima verificacion cruzada es la vigente (tras el reintento por recorte, si hubo).
        checks = [s for s in trace if s.get("action") == "cross_check"]
        cross_check = checks[-1] if checks else None
        crop_retry = next((s for s in trace if s.get("action") == "crop_retry"), None)
        if cross_check is None:
            check_md = "no aplica (el respaldo determinista siempre pide revisión)"
        elif cross_check.get("unsupported"):
            check_md = (
                "⚠️ sin respaldo OCR/TrOCR: "
                + ", ".join(f"`{name}`" for name in cross_check["unsupported"])
                + " → revisión humana"
            )
        else:
            check_md = "✅ campos clave respaldados por OCR/TrOCR"
        if crop_retry is not None:
            fixed = ", ".join(f"`{name}`" for name in crop_retry.get("applied") or {}) or "ninguno"
            check_md += f" · reintento por recorte ({len(crop_retry.get('crops') or [])} "
            check_md += f"recorte(s); corregido: {fixed})"
        rereads = sum(r["motor"] != "ocr" for r in regions)
        needs_review = (invoice.get("extraction") or {}).get("needs_review")
        summary = (
            "".join(f"{w}  \n" for w in warnings)
            + f"**Ruta:** {route}"
            + (f" (motivo: `{fallback}`)" if fallback else "")
            + "  \n"
            f"**Modelo HTR:** TrOCR-{htr_name.upper()} · "
            f"**Regiones:** {len(regions)} · **Relecturas HTR:** {rereads} · "
            f"**Latencia:** {latency_s:.1f} s  \n"
            f"**Validación:** {'✅ válida' if validation['valid'] else '❌ con errores'} · "
            f"**needs_review:** {needs_review} · **Perfil fiscal:** {profile}  \n"
            f"**Verificación cruzada:** {check_md}"
        )
        rows = [
            [r["region_id"], r["motor"], r["motivo"], r["texto"], round(r["confianza"], 3)]
            for r in regions
        ]
        return DocumentResult(
            annotated_image=draw_regions(document, regions),
            summary_md=summary,
            region_rows=rows,
            invoice=invoice,
            validation=validation,
            trace=trace,
            route=route,
            fallback_reason=fallback,
            latency_s=latency_s,
            cross_check=cross_check,
            image_quality=quality,
            warnings=warnings,
            kpi_html=render_kpi_cards(invoice, validation, expected),
            ground_truth_match=compare_with_expected(invoice, expected),
            review_defaults={
                "invoice_number": str(invoice.get("invoice_number") or ""),
                "issue_date": str(invoice.get("issue_date") or ""),
                "total": _format_total(invoice.get("total")),
            },
        )

    def save_review(
        self,
        invoice: Mapping[str, Any] | None,
        invoice_number: Any,
        issue_date: Any,
        total: Any,
        note: Any = None,
    ) -> tuple[str, dict[str, Any], str]:
        """Re-valida y guarda la correccion. Devuelve `(mensaje_md, registro, ruta_json)`."""
        if not invoice:
            raise UserFacingError("Primero procesa un documento en esta pestaña.")
        try:
            result = self.annotation_store.save(
                invoice,
                invoice_number=invoice_number,
                issue_date=issue_date,
                total=total,
                note=note,
            )
        except AnnotationError as exc:
            raise UserFacingError(f"Corrección no válida: {exc}") from exc
        validation = result.validation
        status = "✅ válida" if validation.get("valid") else "⚠️ con errores aritméticos"
        message = (
            f"{result.message}  \n**Re-validación:** {status} · "
            f"**needs_review:** {validation.get('needs_review')} · "
            f"**Campos corregidos:** {', '.join(result.record['corrected_fields']) or 'ninguno'}"
        )
        path = self._write_download(result.record)
        return message, result.record, path

    @staticmethod
    def _write_download(record: Mapping[str, Any]) -> str:
        directory = Path(os.environ.get("GRADIO_TEMP_DIR") or tempfile.gettempdir()) / "annotations"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"annotation-{str(record['annotation_id'])[:8]}.json"
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(path)

    # -- Pestana 2 -------------------------------------------------------------------

    def compare_htr(self, image: Any, reference: str | None = None) -> list[list[Any]]:
        """Tabla E00 vs E01 vs E02: transcripcion, confianza, latencia y CER/WER (con referencia).

        Cada modelo se crea justo antes de usarlo (carga perezosa), en orden E00, E01, E02.
        """
        if image is None:
            raise UserFacingError("Sube el recorte de una línea manuscrita.")
        try:
            line = load_document_image(image, max_pixels=MAX_DOCUMENT_PIXELS)
        except Exception as exc:
            raise UserFacingError("No se pudo abrir la imagen de la línea.") from exc
        ref = (reference or "").strip()
        rows: list[list[Any]] = []
        for model in ("e00", "e01", "e02"):
            label = HTR_LABELS[model]
            rec = self.registry.htr(model).recognize(line)
            rows.append(
                [
                    label,
                    rec.text,
                    round(float(rec.confidence), 3),
                    round(float(rec.latency_ms), 1),
                    round(cer(ref, rec.text), 4) if ref else None,
                    round(wer(ref, rec.text), 4) if ref else None,
                ]
            )
        return rows


# --- Gradio + FastAPI ---------------------------------------------------------------------


def _ui_call(fn: Callable[..., Any], *args: Any) -> Any:
    """Convierte errores en `gr.Error` amigables (sin tracebacks en la UI)."""
    import gradio as gr

    try:
        return fn(*args)
    except UserFacingError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        incident = uuid.uuid4().hex[:8]
        logger.exception("error inesperado (incidente %s)", incident)
        raise gr.Error(
            f"Error interno al procesar la solicitud (incidente {incident}). "
            "Inténtalo de nuevo; si persiste, revisa los logs del contenedor."
        ) from exc


def app_theme() -> Any:
    """Tema sobrio (Soft) con fuentes del sistema: sin descargas de Google Fonts."""
    import gradio as gr

    return gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
        radius_size="md",
        font=["ui-sans-serif", "system-ui", "Segoe UI", "Roboto", "Helvetica Neue", "sans-serif"],
        font_mono=["ui-monospace", "SFMono-Regular", "Consolas", "Liberation Mono", "monospace"],
    )


def _style_kwargs(target: Callable[..., Any]) -> dict[str, Any]:
    """`theme`/`css` solo si `target` los acepta (Gradio 5: `Blocks`; Gradio 6: `mount`)."""
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return {}
    style: dict[str, Callable[[], Any]] = {"theme": app_theme, "css": lambda: APP_CSS}
    return {name: factory() for name, factory in style.items() if name in params}


def build_demo(webapp: WebApp) -> Any:
    """Construye la interfaz Gradio (sin lanzarla)."""
    import gradio as gr

    def on_process(
        image: Any, file_value: Any, htr_model: Any, fiscal_profile: Any, expected: Any = None
    ) -> tuple[Any, ...]:
        res: DocumentResult = _ui_call(
            webapp.process_document, image, file_value, htr_model, fiscal_profile, expected
        )
        d = res.review_defaults
        return (
            res.kpi_html,
            res.annotated_image,
            res.summary_md,
            res.region_rows,
            res.invoice,
            res.validation,
            res.trace,
            copy.deepcopy(res.invoice),
            d["invoice_number"],
            d["issue_date"],
            d["total"],
            "",
            "",
            None,
            None,
        )

    def on_load_sample(sample_id: Any) -> tuple[Any, ...]:
        sel: SampleSelection = _ui_call(webapp.load_sample_invoice, sample_id)
        return sel.image, None, sel.fiscal_profile, sel.expected_html, sel.expected

    def on_load_example() -> tuple[Any, ...]:
        return (
            make_fictitious_invoice(),
            None,
            DEFAULT_FISCAL_PROFILE,
            EXPECTED_PLACEHOLDER_HTML,
            None,
        )

    def on_user_upload() -> tuple[str, None]:
        # Un documento propio invalida el ground truth de la plantilla anterior.
        return EXPECTED_PLACEHOLDER_HTML, None

    def on_save(state: Any, number: Any, issue: Any, total: Any, note: Any) -> tuple[Any, ...]:
        return _ui_call(webapp.save_review, state, number, issue, total, note)

    def on_load_line(key: Any) -> tuple[Any, str]:
        return _ui_call(webapp.load_sample_line, key)

    def on_compare(image: Any, reference: Any) -> list[list[Any]]:
        return _ui_call(webapp.compare_htr, image, reference)

    invoice_choices = invoice_sample_choices()
    line_choices = line_sample_choices()
    with gr.Blocks(
        title="Invoice Agent",
        analytics_enabled=False,
        delete_cache=(3600, 3600),
        **_style_kwargs(gr.Blocks.__init__),
    ) as demo:
        gr.HTML(webapp.header_html())
        gr.Markdown(PII_WARNING_MD, elem_classes=["ia-pii"])
        invoice_state = gr.State(None)
        expected_state = gr.State(None)

        with gr.Tab("1 · Extracción de facturas"):
            with gr.Row(equal_height=False):
                # -- Panel izquierdo: entrada y controles ----------------------------
                with gr.Column(scale=5, min_width=320):
                    gr.Markdown("**① Elige un documento**", elem_classes=["ia-step"])
                    sample_choice = gr.Dropdown(
                        choices=invoice_choices,
                        value=invoice_choices[0][1] if invoice_choices else None,
                        label=f"Plantillas de prueba ({DATASET_LABEL})",
                        info="Facturas sintéticas del split test, nunca vistas en entrenamiento.",
                    )
                    with gr.Row():
                        sample_btn = gr.Button("Cargar plantilla", variant="secondary")
                        example_btn = gr.Button("Factura ficticia (offline)")
                    expected_box = gr.HTML(EXPECTED_PLACEHOLDER_HTML)
                    doc_image = gr.Image(type="pil", label="Imagen del documento", height=420)
                    doc_file = gr.File(
                        label="…o sube una imagen o PDF (se usa la página 1, máx. 10 MB)",
                        file_types=[".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"],
                        type="filepath",
                    )
                    gr.Markdown("**② Ajusta el análisis**", elem_classes=["ia-step"])
                    htr_choice = gr.Radio(
                        choices=[("TrOCR-E02 (facturas-es)", "e02"), ("TrOCR-E01", "e01")],
                        value=webapp.config.default_htr_model,
                        label="Modelo HTR para relecturas manuscritas",
                    )
                    fiscal_choice = gr.Radio(
                        choices=list(FISCAL_PROFILES),
                        value=DEFAULT_FISCAL_PROFILE,
                        label="Perfil fiscal",
                        info="GEN = sin reglas por país · PE = RUC/PEN-USD · AR = CUIT/ARS-USD",
                    )
                    process_btn = gr.Button("Analizar factura", variant="primary", size="lg")

                # -- Panel derecho: resultados ejecutivos primero --------------------
                with gr.Column(scale=7, min_width=420):
                    kpi_box = gr.HTML(render_kpi_cards(None, None))
                    doc_summary = gr.Markdown()
                    doc_annotated = gr.Image(
                        label="Imagen anotada por motor", interactive=False, height=520
                    )
                    gr.HTML(region_legend_html())
                    doc_regions = gr.Dataframe(
                        headers=REGION_HEADERS,
                        label="Regiones en orden de lectura: motor elegido y motivo",
                        wrap=True,
                        interactive=False,
                    )

                    with gr.Group():
                        gr.Markdown(
                            "### 📝 Revisión humana (Active Learning)\n"
                            "Corrige los campos clave y guarda el registro "
                            "(Blob `annotations/web-feedback/` + descarga JSON). Deja un campo "
                            "vacío si el documento no lo contiene. No escribas datos personales "
                            "en la nota."
                        )
                        with gr.Row():
                            rev_number = gr.Textbox(label="invoice_number")
                            rev_date = gr.Textbox(label="issue_date (YYYY-MM-DD)")
                            rev_total = gr.Textbox(label="total")
                        rev_note = gr.Textbox(
                            label="Nota (opcional, máx. 500 caracteres)", max_lines=3
                        )
                        save_btn = gr.Button("Re-validar y guardar corrección", variant="secondary")
                        rev_status = gr.Markdown()
                        with gr.Row():
                            rev_record = gr.JSON(label="Registro de anotación")
                            rev_file = gr.File(label="Descargar registro JSON", interactive=False)

                    with gr.Accordion("JSON completo (invoice.json)", open=False):
                        doc_json = gr.JSON(label="invoice.json")
                    with gr.Accordion(
                        "Detalle de validación (esquema, aritmética y perfil fiscal)", open=False
                    ):
                        doc_validation = gr.JSON(label="Validación")
                    with gr.Accordion(
                        "Traza del agente (herramientas, crosscheck y reintento por recorte)",
                        open=False,
                    ):
                        doc_trace = gr.JSON(label="Traza sanitizada")

            process_outputs = [
                kpi_box,
                doc_annotated,
                doc_summary,
                doc_regions,
                doc_json,
                doc_validation,
                doc_trace,
                invoice_state,
                rev_number,
                rev_date,
                rev_total,
                rev_note,
                rev_status,
                rev_record,
                rev_file,
            ]
            process_inputs = [doc_image, doc_file, htr_choice, fiscal_choice, expected_state]
            load_outputs = [doc_image, doc_file, fiscal_choice, expected_box, expected_state]
            process_btn.click(on_process, process_inputs, process_outputs)
            # Flujo de 1 clic: cargar y analizar (solo si la carga tuvo exito).
            sample_btn.click(on_load_sample, [sample_choice], load_outputs).success(
                on_process, process_inputs, process_outputs
            )
            example_btn.click(on_load_example, None, load_outputs).success(
                on_process, process_inputs, process_outputs
            )
            doc_image.upload(on_user_upload, None, [expected_box, expected_state])
            doc_file.upload(on_user_upload, None, [expected_box, expected_state])
            save_btn.click(
                on_save,
                [invoice_state, rev_number, rev_date, rev_total, rev_note],
                [rev_status, rev_record, rev_file],
            )

        with gr.Tab("2 · Transferencia HTR (E00 → E01 → E02)"):
            gr.Markdown(
                "Compara TrOCR-base (E00), TrOCR-E01 (ajustado en CATMuS-es) y TrOCR-E02 "
                "(ajustado además en facturas en español) sobre el recorte de **una línea** "
                "manuscrita. La primera vez se descarga cada modelo (fijado por commit SHA); "
                "como máximo 2 modelos quedan residentes en RAM."
            )
            with gr.Row(equal_height=False):
                with gr.Column(scale=5, min_width=320):
                    line_choice = gr.Dropdown(
                        choices=line_choices,
                        value=line_choices[0][1] if line_choices else None,
                        label=f"Recortes manuscritos de prueba ({DATASET_LABEL})",
                    )
                    line_sample_btn = gr.Button("Cargar ejemplo", variant="secondary")
                    line_image = gr.Image(type="pil", label="Línea manuscrita", height=180)
                    line_ref = gr.Textbox(label="Texto de referencia (opcional, para CER/WER)")
                    line_btn = gr.Button("Comparar E00, E01 y E02", variant="primary", size="lg")
                with gr.Column(scale=7, min_width=420):
                    line_out = gr.Dataframe(
                        headers=HTR_HEADERS,
                        label="TrOCR-E00 frente a TrOCR-E01 y TrOCR-E02",
                        wrap=True,
                        interactive=False,
                    )
                    gr.Markdown(
                        "CER/WER más bajos = mejor transcripción. La transferencia esperada es "
                        "**E00 → E01 → E02**: el modelo base en inglés falla con la escritura en "
                        "español y cada ajuste fino reduce el error.",
                        elem_classes=["ia-muted"],
                    )
            line_btn.click(on_compare, [line_image, line_ref], [line_out])
            line_sample_btn.click(on_load_line, [line_choice], [line_image, line_ref]).success(
                on_compare, [line_image, line_ref], [line_out]
            )

        with gr.Accordion("Acerca de · configuración técnica", open=False):
            gr.Markdown(webapp.config_details_markdown())

    # Un trabajo a la vez por replica: TrOCR en CPU no admite concurrencia sin riesgo de OOM.
    demo.queue(default_concurrency_limit=1, max_size=8)
    return demo


def create_fastapi_app(
    webapp: WebApp,
    demo: Any | None = None,
    *,
    turnstile_secret: str | None = None,
    turnstile_http_post: Callable[[str, Mapping[str, str], float], bytes] | None = None,
) -> Any:
    """FastAPI con `GET /healthz` registrado ANTES de montar Gradio en `/`."""
    import inspect

    import gradio as gr
    from fastapi import FastAPI

    from invoice_agent.web.turnstile import install_turnstile_gate

    app = FastAPI(title="Invoice Agent Web", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    install_turnstile_gate(
        app,
        webapp.config,
        secret=turnstile_secret,
        http_post=turnstile_http_post,
    )

    demo = demo if demo is not None else build_demo(webapp)
    supported = inspect.signature(gr.mount_gradio_app).parameters
    optional_kwargs = {
        "max_file_size": MAX_FILE_SIZE_LABEL,
        "ssr_mode": False,  # sin servidor Node.js en el contenedor
        "mcp_server": False,
    }
    mount_kwargs: dict[str, Any] = {"path": "/"}
    mount_kwargs.update({k: v for k, v in optional_kwargs.items() if k in supported})
    # Gradio 6 recibe el tema y el CSS al montar (en Gradio 5 ya van en `gr.Blocks`).
    mount_kwargs.update(_style_kwargs(gr.mount_gradio_app))
    # Nunca share=True: la app se sirve solo por el ingress de Container Apps.
    return gr.mount_gradio_app(app, demo, **mount_kwargs)


def create_asgi_app(
    config: WebAppConfig | None = None,
    *,
    webapp: WebApp | None = None,
) -> Any:
    """Punto de entrada ASGI. No carga ningun modelo (carga perezosa al primer uso)."""
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    if webapp is None:
        webapp = WebApp(config or WebAppConfig.from_env())
    return create_fastapi_app(webapp)


__all__ = [
    "HTR_HEADERS",
    "HTR_LABELS",
    "REGION_COLORS",
    "REGION_HEADERS",
    "DocumentResult",
    "EngineRegistry",
    "RecordingEngine",
    "SampleSelection",
    "UserFacingError",
    "WebApp",
    "app_theme",
    "build_demo",
    "compare_with_expected",
    "create_asgi_app",
    "create_fastapi_app",
    "draw_regions",
    "is_auto_accepted",
    "make_fictitious_invoice",
    "region_legend_html",
    "regions_from_trace",
    "render_expected_card",
    "render_kpi_cards",
    "render_status_bar",
]
