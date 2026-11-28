"""Herramientas seguras en formato OpenAI tool-calling para el agente."""

from __future__ import annotations

import json
import math
from typing import Any

from invoice_agent.agent.engines import OCREngine, TextRegion, load_document_image
from invoice_agent.agent.validate import DEFAULT_FISCAL_PROFILE, normalize_fiscal_profile
from invoice_agent.agent.validate import validate_invoice as run_invoice_validation

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "ocr_document",
            "description": (
                "Ejecuta OCR sobre la imagen del documento actual y devuelve las regiones "
                "detectadas con region_id, bbox, text y confidence."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_handwritten",
            "description": (
                "Recorta las regiones indicadas por region_id dentro de los limites de la imagen "
                "y las relee con el motor HTR TrOCR (e01 o base)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "region_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": "Lista de region_id devueltos por ocr_document.",
                    },
                    "model": {
                        "type": "string",
                        "enum": ["e01", "base"],
                        "default": "e01",
                        "description": "Variante TrOCR a usar ('e01' fine-tuned o 'base').",
                    },
                },
                "required": ["region_ids"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_invoice",
            "description": (
                "Valida el JSON estructurado de la factura contra data/schemas/invoice.json "
                "y reglas aritmeticas."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "invoice": {
                        "type": "object",
                        "description": "Objeto JSON de factura a validar.",
                    },
                },
                "required": ["invoice"],
                "additionalProperties": False,
            },
        },
    },
]


def _clamp_bbox(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    lo_x, hi_x = min(x1, x2), max(x1, x2)
    lo_y, hi_y = min(y1, y2), max(y1, y2)

    ix1 = max(0, min(width - 1, math.floor(lo_x)))
    iy1 = max(0, min(height - 1, math.floor(lo_y)))
    ix2 = max(ix1 + 1, min(width, math.ceil(hi_x)))
    iy2 = max(iy1 + 1, min(height, math.ceil(hi_y)))
    return (ix1, iy1, ix2, iy2)


class AgentToolbox:
    """Despachador seguro de herramientas sobre el documento en curso."""

    _ALLOWED_TOOLS = frozenset({"ocr_document", "read_handwritten", "validate_invoice"})

    def __init__(
        self,
        image: Any,
        ocr_engine: OCREngine,
        htr_e01_engine: OCREngine,
        *,
        htr_base_engine: OCREngine | None = None,
        fiscal_profile: str = DEFAULT_FISCAL_PROFILE,
    ) -> None:
        self._image = load_document_image(image)
        self._fiscal_profile = normalize_fiscal_profile(fiscal_profile)
        self._ocr_engine = ocr_engine
        self._htr_e01_engine = htr_e01_engine
        self._htr_base_engine = htr_base_engine
        self._regions: dict[str, TextRegion] = {}
        self._ocr_executed = False

    @property
    def current_regions(self) -> list[TextRegion]:
        """Devuelve la vista actual de regiones (actualizadas tras relecturas HTR)."""
        return list(self._regions.values())

    def ocr_document(self) -> list[dict[str, Any]]:
        """Ejecuta OCR en la imagen actual y devuelve `{region_id, bbox, text, confidence}`."""
        detected = self._ocr_engine.detect_and_recognize(self._image)
        self._regions = {region.region_id: region for region in detected}
        self._ocr_executed = True
        return [
            {
                "region_id": region.region_id,
                "bbox": [float(coord) for coord in region.bbox],
                "text": region.text,
                "confidence": float(region.confidence),
            }
            for region in detected
        ]

    def read_handwritten(self, region_ids: list[str], model: str = "e01") -> dict[str, Any]:
        """Recorta las regiones solicitadas (acotadas a la imagen) y las relee con TrOCR."""
        if not self._ocr_executed:
            raise ValueError("ocr_document debe ejecutarse antes de read_handwritten")
        if model not in {"e01", "base"}:
            raise ValueError(f"modelo HTR invalido: {model!r}; permitidos: 'e01' o 'base'")
        if not isinstance(region_ids, list) or not region_ids:
            raise ValueError("region_ids debe ser una lista no vacia de identificadores")

        engine = self._htr_e01_engine if model == "e01" else self._htr_base_engine
        if engine is None:
            raise ValueError(f"el motor HTR {model!r} no esta configurado")

        for rid in region_ids:
            if not isinstance(rid, str) or rid not in self._regions:
                raise ValueError(f"region_id invalido o desconocido: {rid!r}")

        results: list[dict[str, Any]] = []
        for rid in region_ids:
            region = self._regions[rid]
            crop_box = _clamp_bbox(region.bbox, self._image.width, self._image.height)
            cropped = self._image.crop(crop_box)
            rec = engine.recognize(cropped)
            self._regions[rid] = TextRegion(
                region_id=rid,
                bbox=region.bbox,
                text=rec.text,
                confidence=float(rec.confidence),
                engine=rec.engine,
            )
            results.append(
                {
                    "region_id": rid,
                    "bbox": [float(coord) for coord in region.bbox],
                    "text": rec.text,
                    "confidence": float(rec.confidence),
                    "engine": rec.engine,
                    "latency_ms": float(rec.latency_ms),
                }
            )
        return {"model": model, "results": results}

    def validate_invoice(self, invoice: dict[str, Any]) -> dict[str, Any]:
        """Valida la factura usando `validate.py` (con el perfil fiscal) y devuelve el reporte."""
        return run_invoice_validation(invoice, fiscal_profile=self._fiscal_profile).to_dict()

    def dispatch(self, name: str, arguments: dict[str, Any] | str | None = None) -> dict[str, Any]:
        """Despacha de forma segura una llamada de herramienta por nombre."""
        if name not in self._ALLOWED_TOOLS:
            return {"ok": False, "error": f"herramienta no permitida: {name!r}"}

        try:
            if arguments is None:
                parsed: dict[str, Any] = {}
            elif isinstance(arguments, str):
                parsed = json.loads(arguments) if arguments.strip() else {}
            elif isinstance(arguments, dict):
                parsed = arguments
            else:
                raise TypeError("arguments debe ser dict o JSON string")

            if not isinstance(parsed, dict):
                raise TypeError("los argumentos de la herramienta deben ser un objeto JSON")

            if name == "ocr_document":
                if parsed:
                    raise ValueError("ocr_document no acepta argumentos")
                return {"ok": True, "regions": self.ocr_document()}

            if name == "read_handwritten":
                allowed_keys = {"region_ids", "model"}
                extra = set(parsed) - allowed_keys
                if extra:
                    raise ValueError(
                        f"argumentos no permitidos en read_handwritten: {sorted(extra)}"
                    )
                if "region_ids" not in parsed:
                    raise ValueError("falta region_ids")
                return {
                    "ok": True,
                    **self.read_handwritten(
                        parsed["region_ids"],
                        model=parsed.get("model", "e01"),
                    ),
                }

            allowed_keys = {"invoice"}
            extra = set(parsed) - allowed_keys
            if extra:
                raise ValueError(f"argumentos no permitidos en validate_invoice: {sorted(extra)}")
            if "invoice" not in parsed:
                raise ValueError("falta invoice")
            return {"ok": True, **self.validate_invoice(parsed["invoice"])}
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return {"ok": False, "error": str(exc)}
