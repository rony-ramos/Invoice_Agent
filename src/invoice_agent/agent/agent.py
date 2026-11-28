"""Orquestador principal `InvoiceAgent` con bucle tool-calling y fallback determinista."""

from __future__ import annotations

import base64
import io
import json
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from invoice_agent.agent.crop import DEFAULT_UPSCALE_SIDE, FieldCrop, plan_field_crop, upscale_crop
from invoice_agent.agent.engines import OCREngine, TextRegion, load_document_image
from invoice_agent.agent.llm import LLMClient, LLMResponse, ToolCall, sanitize_for_trace
from invoice_agent.agent.policy import RoutingPolicy
from invoice_agent.agent.tools import TOOL_SPECS, AgentToolbox
from invoice_agent.agent.validate import (
    DEFAULT_FISCAL_PROFILE,
    apply_validation,
    normalize_fiscal_profile,
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)

_SYSTEM_PROMPT = (
    "Eres un agente extractor de facturas estructuradas. Ya dispones de las regiones "
    "detectadas por ocr_document. Decide si alguna region manuscrita o de baja confianza "
    "requiere relectura con read_handwritten, construye un JSON valido segun el esquema "
    "invoice.json y verificalo llamando a validate_invoice.\n\n"
    "ESQUEMA invoice.json (additionalProperties: false en la raiz y en cada objeto):\n"
    "- document_id: string (REQUERIDO; usa el document_id recibido)\n"
    "- source_dataset_id: string con patron ^DS-[0-9]{2}$ "
    "(omite si el texto no indica un dataset)\n"
    '- document_type: "invoice" | "receipt" | "form" | "other"\n'
    '- language: codigo BCP-47 (ej. "en", "es")\n'
    "- invoice_number: string\n"
    "- issue_date: string YYYY-MM-DD\n"
    "- due_date: string YYYY-MM-DD\n"
    '- currency: codigo ISO 4217 de 3 mayusculas (ej. "USD", "EUR", "PEN")\n'
    '- vendor: {"name": string, "tax_id": string, "address": string}\n'
    '- customer: {"name": string, "tax_id": string, "address": string}\n'
    '- line_items: [{"description": string, "quantity": number, '
    '"unit_price": number, "amount": number}]\n'
    "- subtotal: number\n"
    "- tax_total: number\n"
    "- total: number\n"
    '- extraction: {"engine": string, "confidence": number entre 0 y 1, '
    '"needs_review": boolean}\n\n'
    "REGLAS:\n"
    "(a) No inventes claves extra: solo las listadas arriba, en la raiz y en cada objeto.\n"
    "(b) Omite los campos desconocidos y NUNCA uses null (el esquema no admite null).\n"
    "(c) Convierte las fechas a YYYY-MM-DD y los montos a number, sin simbolos de moneda "
    'ni separadores de miles (ej. "$1,234.50" -> 1234.5).\n'
    "(d) Extrae siempre invoice_number, issue_date y total cuando aparezcan en el texto, "
    "y valida la factura final llamando a validate_invoice."
)

# Reglas extra cuando el mensaje incluye la imagen de la pagina (ruta VLM).
_VISION_RULES = (
    "\n\nIMAGEN DE LA PAGINA:\n"
    "(e) Recibes tambien la imagen del documento: es la fuente principal. Las regiones OCR "
    "(texto, bbox, confianza) son pistas con coordenadas y pueden contener errores.\n"
    "(f) Copia invoice_number exactamente como se ve, digito por digito: no omitas, agregues "
    "ni cambies digitos iniciales o finales. Si un digito es ilegible, relee su region con "
    "read_handwritten o deja el campo fuera.\n"
    "(g) Si la imagen y el OCR discrepan en un campo clave, prefiere la imagen."
)
DEFAULT_VISION_MAX_SIDE = 1600
_VISION_JPEG_QUALITY = 85

# Reintento visual focalizado por recorte (solo con cross_check=True).
DEFAULT_MAX_CROP_RETRIES = 1
MAX_CROP_RETRIES_LIMIT = 3
_CROP_RETRY_PROMPT = (
    "Eres un verificador de campos de facturas. Recibes recortes ampliados de un documento, "
    "uno por campo, con el valor extraido antes y el texto OCR de esa zona (puede tener "
    "errores). Lee cada campo SOLO como se ve en su recorte. Responde unicamente con un "
    'objeto JSON {"<campo>": valor} con los campos indicados: invoice_number como string '
    "exacto (digito por digito), issue_date como YYYY-MM-DD y total como number sin simbolos "
    "ni separadores de miles. Si un campo no es legible en su recorte, usa null. No inventes."
)
_ISO_DATE_VALUE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# --- Extraccion determinista (fallback) -------------------------------------------------
# Monto: etiqueta opcionalmente seguida de "(USD)", ":", codigo ISO o simbolo de moneda.
_AMOUNT_PATTERN = (
    r"[\s:]*(?:\((?-i:[A-Z]{3})\))?[\s:]*"
    r"(?:(?-i:[A-Z]{3})|[$€£]|S/\.?)?\s*"
    r"(\d{1,3}(?:[,.\s]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)"
    r"(?![\d/\-])"
)
_PRIORITY_TOTAL_RES = tuple(
    re.compile(rf"\b{label}\b{_AMOUNT_PATTERN}", re.IGNORECASE)
    for label in (r"grand\s+total", r"total\s+due", r"amount\s+due", r"importe\s+total")
)
# "Total" suelto: excluye "Subtotal" y "Total Tax/VAT/IGV/IVA".
_PLAIN_TOTAL_RE = re.compile(
    rf"(?<![A-Za-z])total\b(?!\s*(?:tax|vat|igv|iva)\b){_AMOUNT_PATTERN}", re.IGNORECASE
)
_INVOICE_NUMBER_RES = (
    re.compile(
        r"\b(?:invoice|factura)\s*"
        r"(?:number|num\b\.?|nro\b\.?|no\b\.?|n[°º]\.?|#)"
        r"\s*[:#.]?\s*([A-Za-z0-9][A-Za-z0-9\-/]{0,39})",
        re.IGNORECASE,
    ),
    re.compile(r"\b(INV-[A-Za-z0-9][A-Za-z0-9\-/]{0,39})", re.IGNORECASE),
)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")
_MONTH_NAME_DATE_RE = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+"
    r"(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
    re.IGNORECASE,
)
_ISSUE_DATE_LABEL_RE = re.compile(
    r"\b(?:invoice\s+date|issue\s+date|date\s+of\s+issue|fecha\s+de\s+emisi[oó]n)\b",
    re.IGNORECASE,
)
# Fechas numericas ambiguas (ambos componentes <= 12): DD/MM si el texto parece espanol,
# MM/DD en otro caso (DS-03 es un benchmark en ingles).
_SPANISH_HINT_RE = re.compile(r"\b(?:factura|fecha|importe|emisi[oó]n)\b", re.IGNORECASE)


def _strip_nulls(obj: Any) -> Any:
    """Elimina recursivamente claves `None` y objetos que quedan vacios (p. ej. `vendor: {}`).

    El esquema `invoice.json` no admite `null` y los LLM suelen emitirlo para campos
    desconocidos. La raiz se conserva aunque quede vacia; la entrada no se muta.
    """
    if isinstance(obj, Mapping):
        cleaned: dict[str, Any] = {}
        for key, value in obj.items():
            if value is None:
                continue
            value = _strip_nulls(value)
            if isinstance(value, dict) and not value:
                continue
            cleaned[key] = value
        return cleaned
    if isinstance(obj, (list, tuple)):
        items = [_strip_nulls(item) for item in obj if item is not None]
        return [item for item in items if not (isinstance(item, dict) and not item)]
    return obj


def _parse_amount(raw: str) -> float | None:
    """Convierte `1,234.56`, `1.234,56`, `1 234,5` o `118` a float."""
    text = raw.replace(" ", "")
    if "," in text and "." in text:
        decimal_sep = "," if text.rfind(",") > text.rfind(".") else "."
        thousands_sep = "." if decimal_sep == "," else ","
        text = text.replace(thousands_sep, "").replace(decimal_sep, ".")
    else:
        for sep in (",", "."):
            if sep in text:
                head, _, tail = text.rpartition(sep)
                # Un separador seguido de 1-2 digitos es decimal; con 3 digitos, de miles.
                if len(tail) <= 2:
                    text = f"{head.replace(sep, '')}.{tail}"
                else:
                    text = text.replace(sep, "")
                break
    try:
        return float(text)
    except ValueError:
        return None


def _safe_iso_date(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _find_dates(text: str, *, prefer_day_first: bool) -> list[tuple[int, str]]:
    """Devuelve `(posicion, fecha ISO)` de las fechas reconocibles en `text`, en orden."""
    found: list[tuple[int, str]] = []
    for m in _ISO_DATE_RE.finditer(text):
        iso = _safe_iso_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if iso:
            found.append((m.start(), iso))
    for m in _NUMERIC_DATE_RE.finditer(text):
        first, second, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        day_first = first > 12 or (second <= 12 and prefer_day_first)
        day, month = (first, second) if day_first else (second, first)
        iso = _safe_iso_date(year, month, day)
        if iso:
            found.append((m.start(), iso))
    for m in _MONTH_NAME_DATE_RE.finditer(text):
        month = _MONTHS.index(m.group(1).lower()) + 1
        iso = _safe_iso_date(int(m.group(3)), month, int(m.group(2)))
        if iso:
            found.append((m.start(), iso))
    return sorted(found)


def _extract_basic_fields(texts: Sequence[str]) -> dict[str, Any]:
    """Extrae `invoice_number`, `issue_date` y `total` del texto OCR con regex conservadoras.

    Solo incluye los campos que encuentra; nunca emite `None`.
    """
    text = "\n".join(t for t in texts if isinstance(t, str) and t.strip())
    fields: dict[str, Any] = {}
    if not text:
        return fields

    for pattern in _INVOICE_NUMBER_RES:
        match = next(
            (m for m in pattern.finditer(text) if any(ch.isdigit() for ch in m.group(1))),
            None,
        )
        if match:
            fields["invoice_number"] = match.group(1).rstrip("-/.")
            break

    dates = _find_dates(text, prefer_day_first=bool(_SPANISH_HINT_RE.search(text)))
    if dates:
        label = _ISSUE_DATE_LABEL_RE.search(text)
        labeled = [d for d in dates if d[0] >= label.end()] if label else []
        fields["issue_date"] = (labeled or dates)[0][1]

    total: float | None = None
    for pattern in _PRIORITY_TOTAL_RES:
        match = pattern.search(text)
        if match:
            total = _parse_amount(match.group(1))
            if total is not None:
                break
    if total is None:
        # El "Total" suelto mas abajo en el documento suele ser el importe final.
        for match in reversed(list(_PLAIN_TOTAL_RE.finditer(text))):
            total = _parse_amount(match.group(1))
            if total is not None:
                break
    if total is not None:
        fields["total"] = total
    return fields


def _coerce_field_value(name: str, raw: Any) -> Any:
    """Valor propuesto por el LLM para un campo clave, normalizado; None si no es valido."""
    if raw is None or isinstance(raw, bool):
        return None
    if name == "invoice_number":
        text = str(raw).strip() if isinstance(raw, (str, int)) else ""
        return text if 0 < len(text) <= 64 else None
    if name == "issue_date":
        if not isinstance(raw, str) or not _ISO_DATE_VALUE_RE.match(raw.strip()):
            return None
        try:
            return date.fromisoformat(raw.strip()).isoformat()
        except ValueError:
            return None
    if name == "total":
        value = _parse_amount(raw) if isinstance(raw, str) else raw
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            return number if math.isfinite(number) else None
    return None


def _extract_json_dict(content: str | None) -> dict[str, Any] | None:
    if not content or not isinstance(content, str):
        return None
    stripped = content.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        stripped = match.group(1).strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _assistant_message_from_response(response: LLMResponse) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": response.content}
    if response.tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                },
            }
            for tc in response.tool_calls
        ]
    return msg


class InvoiceAgent:
    """Agente inteligente de extraccion de facturas con respaldo determinista."""

    def __init__(
        self,
        ocr_engine: OCREngine,
        htr_e01_engine: OCREngine,
        *,
        htr_base_engine: OCREngine | None = None,
        llm_client: LLMClient | None = None,
        policy: RoutingPolicy | None = None,
        max_steps: int = 6,
        vision: bool = False,
        vision_max_side: int = DEFAULT_VISION_MAX_SIDE,
        cross_check: bool = False,
        fiscal_profile: str = DEFAULT_FISCAL_PROFILE,
        max_crop_retries: int = DEFAULT_MAX_CROP_RETRIES,
    ) -> None:
        """Crea el agente.

        - `vision=True` envia ademas la imagen de la pagina al LLM (ruta VLM dentro del bucle,
          con las mismas herramientas y el reintento de validacion).
        - `cross_check=True` exige respaldo OCR/TrOCR para los campos clave de la salida del
          LLM; si falta, la factura queda `needs_review`. Ambos vienen apagados por defecto
          para reproducir las evaluaciones previas (M3).
        - `fiscal_profile` (`GEN` | `PE` | `AR`) agrega las reglas fiscales por pais de
          `validate.py` a la herramienta `validate_invoice` y a la validacion final.
        - `max_crop_retries` (por defecto 1; 0 lo desactiva): si la verificacion cruzada deja
          campos clave sin respaldo, recorta la region de cada campo con margen y la relee
          con el HTR (y, con `vision=True`, la envia ampliada al LLM en una sola llamada)
          para confirmarlo o corregirlo. Solo actua con `cross_check=True`.

        El agente no guarda estado de ninguna factura: `run()` se puede llamar en paralelo
        desde varios hilos sobre la misma instancia.
        """
        if max_steps < 1:
            raise ValueError("max_steps debe ser >= 1")
        if isinstance(vision_max_side, bool) or vision_max_side < 256:
            raise ValueError("vision_max_side debe ser un entero >= 256")
        if (
            isinstance(max_crop_retries, bool)
            or not isinstance(max_crop_retries, int)
            or not 0 <= max_crop_retries <= MAX_CROP_RETRIES_LIMIT
        ):
            raise ValueError(
                f"max_crop_retries debe ser un entero entre 0 y {MAX_CROP_RETRIES_LIMIT}"
            )
        self.ocr_engine = ocr_engine
        self.htr_e01_engine = htr_e01_engine
        self.htr_base_engine = htr_base_engine
        self.llm_client = llm_client
        self.policy = policy or RoutingPolicy()
        self.max_steps = max_steps
        self.vision = bool(vision)
        self.vision_max_side = int(vision_max_side)
        self.cross_check = bool(cross_check)
        self.fiscal_profile = normalize_fiscal_profile(fiscal_profile)
        self.max_crop_retries = max_crop_retries

    def _encode_jpeg(self, image: Any) -> tuple[str, dict[str, Any]]:
        """Data URI JPEG reducido a `vision_max_side` (en memoria, sin guardar en disco)."""
        page = image.convert("RGB")
        if max(page.width, page.height) > self.vision_max_side:
            page = page.copy()
            page.thumbnail((self.vision_max_side, self.vision_max_side))
        buffer = io.BytesIO()
        page.save(buffer, format="JPEG", quality=_VISION_JPEG_QUALITY, optimize=True)
        raw = buffer.getvalue()
        meta = {"width": page.width, "height": page.height, "jpeg_bytes": len(raw)}
        return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii"), meta

    def _encode_page(self, image: Any) -> tuple[str, dict[str, Any]]:
        """Data URI JPEG de la pagina reducida a `vision_max_side`."""
        return self._encode_jpeg(image)

    def _cross_check_step(
        self,
        invoice: dict[str, Any],
        evidence: Sequence[str],
        *,
        step: int,
        trace: list[dict[str, Any]],
        attempt: int = 0,
    ) -> dict[str, Any]:
        from invoice_agent.agent.crosscheck import cross_check_invoice

        report = cross_check_invoice(invoice, evidence)
        if report["unsupported"]:
            invoice.setdefault("extraction", {})["needs_review"] = True
        entry: dict[str, Any] = {"step": step, "action": "cross_check", **report}
        if attempt:
            entry["after_crop_retry"] = attempt
        entry["needs_review"] = bool((invoice.get("extraction") or {}).get("needs_review"))
        trace.append(sanitize_for_trace(entry))
        return report

    def _ask_llm_about_crops(
        self, invoice: Mapping[str, Any], plans: Sequence[FieldCrop], image: Any
    ) -> dict[str, Any]:
        """Una sola llamada al LLM con todos los recortes ampliados; devuelve sus lecturas."""
        if self.llm_client is None:
            return {}
        request = {
            "fields": [
                {
                    "field": plan.field,
                    "crop": index + 1,
                    "current_value": invoice.get(plan.field),
                    "ocr_text": " ".join(plan.texts),
                }
                for index, plan in enumerate(plans)
            ]
        }
        content: list[dict[str, Any]] = [
            {"type": "text", "text": json.dumps(request, ensure_ascii=False)}
        ]
        for index, plan in enumerate(plans):
            data_uri, _ = self._encode_jpeg(
                upscale_crop(
                    image.crop(plan.bbox),
                    target_side=min(DEFAULT_UPSCALE_SIDE, self.vision_max_side),
                )
            )
            content.append({"type": "text", "text": f"Recorte {index + 1}: {plan.field}"})
            content.append({"type": "image_url", "image_url": {"url": data_uri, "detail": "high"}})
        response = self.llm_client.chat(
            [
                {"role": "system", "content": _CROP_RETRY_PROMPT},
                {"role": "user", "content": content},
            ],
            tools=None,
        )
        parsed = _extract_json_dict(response.content) or {}
        return {plan.field: parsed.get(plan.field) for plan in plans if plan.field in parsed}

    def _crop_retry(
        self,
        invoice: dict[str, Any],
        fields: Sequence[str],
        *,
        image: Any,
        regions: Sequence[TextRegion],
        evidence: Sequence[str],
        step: int,
        attempt: int,
        trace: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[str]] | None:
        """Reintento focalizado: devuelve `(factura_corregida, textos_htr)` o None si no aplica.

        Una correccion del LLM solo se aplica si el nuevo valor queda respaldado por la
        evidencia OCR/TrOCR (incluida la relectura HTR del recorte); si no, se conserva el
        valor original y la factura sigue en revision.
        """
        from invoice_agent.agent.crosscheck import cross_check_invoice

        plans = [
            plan
            for name in fields
            if (
                plan := plan_field_crop(name, invoice.get(name), regions, image.width, image.height)
            )
            is not None
        ]
        event: dict[str, Any] = {
            "step": step,
            "action": "crop_retry",
            "attempt": attempt,
            "fields": list(fields),
            "crops": [
                {"field": p.field, "bbox": list(p.bbox), "region_ids": list(p.region_ids)}
                for p in plans
            ],
        }
        if not plans:
            trace.append(sanitize_for_trace({**event, "skipped": "no_region_found"}))
            return None

        errors: list[str] = []
        htr_texts: dict[str, str] = {}
        if self.htr_e01_engine is not None:
            for plan in plans:
                try:
                    htr_texts[plan.field] = self.htr_e01_engine.recognize(
                        image.crop(plan.bbox)
                    ).text
                except Exception as exc:  # un motor roto no debe tumbar la factura
                    errors.append(f"htr:{plan.field}:{type(exc).__name__}")

        proposals: dict[str, Any] = {}
        llm_used = bool(self.vision and self.llm_client is not None)
        if llm_used:
            try:
                proposals = self._ask_llm_about_crops(invoice, plans, image)
            except Exception as exc:
                errors.append(f"llm:{type(exc).__name__}")

        new_evidence = [*evidence, *htr_texts.values()]
        updated = dict(invoice)
        applied: dict[str, Any] = {}
        rejected: dict[str, Any] = {}
        for name, raw in proposals.items():
            value = _coerce_field_value(name, raw)
            if value is None or value == invoice.get(name):
                continue
            check = cross_check_invoice({name: value}, new_evidence, fields=(name,))
            if check["all_supported"]:
                updated[name] = value
                applied[name] = value
            else:
                rejected[name] = value

        trace.append(
            sanitize_for_trace(
                {
                    **event,
                    "htr_texts": htr_texts,
                    "llm_used": llm_used,
                    "proposals": proposals,
                    "applied": applied,
                    "rejected": rejected,
                    "errors": errors,
                }
            )
        )
        return updated, list(htr_texts.values())

    def _finalize_llm_invoice(
        self,
        invoice: dict[str, Any],
        *,
        evidence_texts: Sequence[str],
        step: int,
        trace: list[dict[str, Any]],
        image: Any = None,
        regions: Sequence[TextRegion] = (),
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Valida, exige respaldo OCR para los campos clave y, si falta, reintenta por recorte.

        Tras cada reintento se vuelven a ejecutar `apply_validation` y `cross_check_invoice`;
        si persiste la discrepancia o falla la validacion, la factura queda `needs_review`.
        """
        final_invoice, _ = apply_validation(invoice, fiscal_profile=self.fiscal_profile)
        if not self.cross_check:
            return final_invoice, trace

        evidence = list(evidence_texts)
        report = self._cross_check_step(final_invoice, evidence, step=step, trace=trace)
        attempt = 0
        while report["unsupported"] and image is not None and attempt < self.max_crop_retries:
            if self.htr_e01_engine is None and not (self.vision and self.llm_client):
                break
            attempt += 1
            retried = self._crop_retry(
                final_invoice,
                report["unsupported"],
                image=image,
                regions=regions,
                evidence=evidence,
                step=step,
                attempt=attempt,
                trace=trace,
            )
            if retried is None:
                break
            candidate, htr_texts = retried
            evidence.extend(htr_texts)
            final_invoice, _ = apply_validation(candidate, fiscal_profile=self.fiscal_profile)
            report = self._cross_check_step(
                final_invoice, evidence, step=step, trace=trace, attempt=attempt
            )
        return final_invoice, trace

    def _run_deterministic_fallback(
        self,
        *,
        toolbox: AgentToolbox,
        document_id: str,
        reason: str,
        step: int,
        trace: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        pending_ids = self.policy.select_region_ids(toolbox.current_regions)
        reread_results: list[dict[str, Any]] = []
        if pending_ids:
            try:
                htr_out = toolbox.read_handwritten(pending_ids, model="e01")
                reread_results = list(htr_out.get("results", []))
            except Exception as exc:
                trace.append(
                    sanitize_for_trace(
                        {
                            "step": step,
                            "action": "fallback_htr_error",
                            "error": str(exc),
                        }
                    )
                )

        regions = toolbox.current_regions
        avg_conf = sum(r.confidence for r in regions) / len(regions) if regions else 0.0
        avg_conf = max(0.0, min(1.0, float(avg_conf)))
        engine_names = sorted({r.engine for r in regions if r.engine}) or ["deterministic"]

        candidate: dict[str, Any] = {
            "document_id": document_id,
            "document_type": "invoice",
            **_extract_basic_fields([r.text for r in regions]),
            "extraction": {
                "engine": f"{'+'.join(engine_names)}+policy",
                "confidence": round(avg_conf, 4),
                "needs_review": True,
            },
        }
        final_invoice, validation = apply_validation(candidate, fiscal_profile=self.fiscal_profile)
        final_invoice.setdefault("extraction", {})["needs_review"] = True

        trace.append(
            sanitize_for_trace(
                {
                    "step": step,
                    "action": "deterministic_fallback",
                    "reason": reason,
                    "reread_region_ids": pending_ids,
                    "reread_count": len(reread_results),
                    "extracted_fields": sorted(
                        k for k in ("invoice_number", "issue_date", "total") if k in final_invoice
                    ),
                    "needs_review": True,
                    "validation": validation.to_dict(),
                }
            )
        )
        return final_invoice, trace

    def run(
        self,
        image: Any,
        *,
        document_id: str | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Ejecuta el agente sobre `image` y devuelve `(invoice_json, trace)`."""
        doc_id = (document_id or "").strip() or f"doc-{uuid.uuid4().hex[:12]}"
        loaded_image = load_document_image(image)
        toolbox = AgentToolbox(
            loaded_image,
            self.ocr_engine,
            self.htr_e01_engine,
            htr_base_engine=self.htr_base_engine,
            fiscal_profile=self.fiscal_profile,
        )
        trace: list[dict[str, Any]] = []

        # Paso 1 obligatorio: OCR del documento completo.
        regions_payload = toolbox.ocr_document()
        trace.append(
            sanitize_for_trace(
                {
                    "step": 1,
                    "action": "ocr_document",
                    "region_count": len(regions_payload),
                    "regions": regions_payload,
                }
            )
        )

        if self.llm_client is None:
            return self._run_deterministic_fallback(
                toolbox=toolbox,
                document_id=doc_id,
                reason="llm_client_not_configured",
                step=2,
                trace=trace,
            )

        # Evidencia para la verificacion cruzada: lectura OCR original + relecturas TrOCR.
        ocr_texts = [str(r.get("text") or "") for r in regions_payload]

        def evidence() -> list[str]:
            return ocr_texts + [r.text for r in toolbox.current_regions]

        user_payload = json.dumps(
            {
                "document_id": doc_id,
                "regions": regions_payload,
                "confidence_threshold": self.policy.confidence_threshold,
            },
            ensure_ascii=False,
        )
        user_content: Any = user_payload
        system_prompt = _SYSTEM_PROMPT
        if self.vision:
            data_uri, page_meta = self._encode_page(loaded_image)
            user_content = [
                {"type": "text", "text": user_payload},
                {"type": "image_url", "image_url": {"url": data_uri, "detail": "high"}},
            ]
            system_prompt = _SYSTEM_PROMPT + _VISION_RULES
            trace.append(sanitize_for_trace({"step": 1, "action": "vision_input", **page_meta}))

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        validation_failures = 0
        fallback_reason = "max_steps_exceeded"
        next_step = 2

        for step in range(2, self.max_steps + 1):
            next_step = step + 1
            try:
                response = self.llm_client.chat(messages, tools=TOOL_SPECS)
            except Exception as exc:
                trace.append(
                    sanitize_for_trace(
                        {
                            "step": step,
                            "action": "llm_error",
                            "error": str(exc),
                        }
                    )
                )
                fallback_reason = "llm_error"
                break

            trace.append(
                sanitize_for_trace(
                    {
                        "step": step,
                        "action": "llm_turn",
                        "tool_calls": [
                            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                            for tc in response.tool_calls
                        ],
                        "has_content": bool(response.content),
                        "finish_reason": response.finish_reason,
                    }
                )
            )
            messages.append(_assistant_message_from_response(response))

            if response.tool_calls:
                abort_to_fallback = False
                for tc in response.tool_calls:
                    arguments = tc.arguments
                    if tc.name == "validate_invoice" and isinstance(
                        arguments.get("invoice"), Mapping
                    ):
                        # El esquema no admite null: se limpia antes de validar.
                        arguments = {**arguments, "invoice": _strip_nulls(arguments["invoice"])}
                    tool_result = toolbox.dispatch(tc.name, arguments)
                    trace.append(
                        sanitize_for_trace(
                            {
                                "step": step,
                                "action": f"tool:{tc.name}",
                                "tool_call_id": tc.id,
                                "arguments": arguments,
                                "result": tool_result,
                            }
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(tool_result, ensure_ascii=False),
                        }
                    )

                    if tc.name == "validate_invoice":
                        if tool_result.get("ok") and tool_result.get("valid"):
                            candidate = arguments.get("invoice")
                            if isinstance(candidate, Mapping):
                                return self._finalize_llm_invoice(
                                    dict(candidate),
                                    evidence_texts=evidence(),
                                    step=step,
                                    trace=trace,
                                    image=loaded_image,
                                    regions=toolbox.current_regions,
                                )
                        validation_failures += 1
                        if validation_failures > 1:
                            fallback_reason = "validation_retry_exhausted"
                            abort_to_fallback = True
                            break

                if abort_to_fallback:
                    break
                continue

            parsed_invoice = _extract_json_dict(response.content)
            if parsed_invoice is not None:
                parsed_invoice = _strip_nulls(parsed_invoice)
                parsed_invoice.setdefault("document_id", doc_id)
                val_report = toolbox.validate_invoice(parsed_invoice)
                trace.append(
                    sanitize_for_trace(
                        {
                            "step": step,
                            "action": "validate_content",
                            "result": val_report,
                        }
                    )
                )
                if val_report.get("valid"):
                    return self._finalize_llm_invoice(
                        parsed_invoice,
                        evidence_texts=evidence(),
                        step=step,
                        trace=trace,
                        image=loaded_image,
                        regions=toolbox.current_regions,
                    )

                validation_failures += 1
                if validation_failures > 1:
                    fallback_reason = "validation_retry_exhausted"
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "La factura fallo validate_invoice. Relee regiones dudosas con "
                            "read_handwritten si es necesario y corrige los errores en 1 "
                            "reintento: " + json.dumps(val_report, ensure_ascii=False)
                        ),
                    }
                )
            else:
                validation_failures += 1
                if validation_failures > 1:
                    fallback_reason = "invalid_llm_output"
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Responde con llamadas a herramientas o un objeto JSON valido "
                            "conforme a invoice.json."
                        ),
                    }
                )

        return self._run_deterministic_fallback(
            toolbox=toolbox,
            document_id=doc_id,
            reason=fallback_reason,
            step=next_step,
            trace=trace,
        )


__all__ = ["DEFAULT_MAX_CROP_RETRIES", "InvoiceAgent", "ToolCall"]
