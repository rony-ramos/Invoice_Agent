"""Recortes focalizados de un campo clave para el reintento visual del agente.

Funciones puras (sin estado ni E/S): localizan la region OCR mas relevante para un campo
(`invoice_number`, `issue_date`, `total`), la unen con su etiqueta o su valor en el mismo
renglon, amplian la caja con un margen seguro acotado a la imagen y devuelven el recorte.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from invoice_agent.agent.engines import TextRegion

BBox = tuple[float, float, float, float]

DEFAULT_MARGIN_RATIO = 0.35
DEFAULT_MIN_MARGIN_PX = 8
# Lado mayor del recorte ampliado que se envia al LLM con vision.
DEFAULT_UPSCALE_SIDE = 1024
MAX_UPSCALE_FACTOR = 4.0
_MIN_SCORE = 0.3

_FIELD_LABEL_RES: dict[str, re.Pattern[str]] = {
    "invoice_number": re.compile(
        r"(?:\b(?:factura|invoice|boleta|recibo|serie|nro|n[uú]m(?:ero)?|number|no)\b|n\s*\.?\s*[º°]|#)",
        re.IGNORECASE,
    ),
    "issue_date": re.compile(r"\b(?:fecha|date|emisi[oó]n|issued?)\b", re.IGNORECASE),
    "total": re.compile(
        r"\b(?:total|importe|amount\s+due|balance\s+due|a\s+pagar)\b", re.IGNORECASE
    ),
}
_DIGITS_RE = re.compile(r"\d")


@dataclass(frozen=True)
class FieldCrop:
    """Region seleccionada para un campo: caja ampliada y regiones que la forman."""

    field: str
    bbox: tuple[int, int, int, int]
    region_ids: tuple[str, ...]
    texts: tuple[str, ...]


def _normalized_box(bbox: Sequence[float]) -> BBox:
    """`(x1, y1, x2, y2)` ordenada; `ValueError` si faltan coordenadas o no son finitas."""
    x1, y1, x2, y2 = (float(c) for c in bbox[:4])
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError("bbox con coordenadas no finitas")
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def _has_valid_box(region: TextRegion) -> bool:
    try:
        _normalized_box(region.bbox)
    except (TypeError, ValueError):
        return False
    return True


def _alnum(text: str) -> str:
    return "".join(ch for ch in str(text).upper() if ch.isalnum())


def _digits(text: str) -> str:
    return "".join(_DIGITS_RE.findall(str(text)))


def _value_similarity(field: str, value: Any, text: str) -> float:
    if not text.strip():
        return 0.0
    if field == "invoice_number":
        target, candidate = _alnum(value), _alnum(text)
    elif field == "total":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 0.0
        if not math.isfinite(float(value)):
            return 0.0
        target, candidate = _digits(f"{float(value):.2f}"), _digits(text)
    elif field == "issue_date":
        # Fechas con distinto formato (20/11/2026 vs 2026-11-20): compara los componentes.
        parts = [p.lstrip("0") for p in str(value).split("-") if p]
        found = [p.lstrip("0") for p in re.findall(r"\d+", text)]
        if not parts or not found:
            return 0.0
        shared = sum(1 for p in parts if p in found or (len(p) == 4 and p[2:] in found))
        return shared / len(parts)
    else:
        return 0.0
    if not target or not candidate:
        return 0.0
    return SequenceMatcher(None, target, candidate).ratio()


def _same_row(a: BBox, b: BBox) -> bool:
    overlap = min(a[3], b[3]) - max(a[1], b[1])
    return overlap >= 0.5 * min(a[3] - a[1], b[3] - b[1])


def locate_field_regions(field: str, value: Any, regions: Sequence[TextRegion]) -> list[TextRegion]:
    """Region mas relevante para `field` (+ su etiqueta o valor vecino en el mismo renglon).

    Puntua cada region por parecido con el valor del LLM y por contener una etiqueta del
    campo. Devuelve `[]` si ninguna region es suficientemente relevante.
    """
    label_re = _FIELD_LABEL_RES.get(field)
    if label_re is None:
        return []
    regions = [r for r in regions if _has_valid_box(r)]
    scored: list[tuple[float, int, TextRegion]] = []
    for index, region in enumerate(regions):
        text = str(region.text or "")
        score = _value_similarity(field, value, text) + (0.5 if label_re.search(text) else 0.0)
        scored.append((score, -index, region))
    if not scored:
        return []
    best_score, _, best = max(scored, key=lambda item: (item[0], item[1]))
    if best_score < _MIN_SCORE:
        return []

    best_box = _normalized_box(best.bbox)
    row_height = max(best_box[3] - best_box[1], 1.0)
    selected = [best]
    for region in regions:
        if region is best:
            continue
        box = _normalized_box(region.bbox)
        gap = max(box[0] - best_box[2], best_box[0] - box[2], 0.0)
        if _same_row(best_box, box) and gap <= 3 * row_height:
            selected.append(region)
    return selected


def expand_bbox(
    bbox: Sequence[float],
    width: int,
    height: int,
    *,
    margin_ratio: float = DEFAULT_MARGIN_RATIO,
    min_margin: int = DEFAULT_MIN_MARGIN_PX,
) -> tuple[int, int, int, int]:
    """Caja con margen (proporcional a la altura, minimo `min_margin`) acotada a la imagen.

    Siempre devuelve una caja valida de al menos 1x1 dentro de `[0, width] x [0, height]`.
    """
    if width < 1 or height < 1:
        raise ValueError("la imagen debe tener al menos 1x1 pixeles")
    x1, y1, x2, y2 = _normalized_box(bbox)
    margin = max(float(min_margin), margin_ratio * max(y2 - y1, 1.0))
    ix1 = max(0, min(width - 1, math.floor(x1 - margin)))
    iy1 = max(0, min(height - 1, math.floor(y1 - margin)))
    ix2 = max(ix1 + 1, min(width, math.ceil(x2 + margin)))
    iy2 = max(iy1 + 1, min(height, math.ceil(y2 + margin)))
    return (ix1, iy1, ix2, iy2)


def union_bbox(regions: Sequence[TextRegion]) -> BBox:
    boxes = [_normalized_box(r.bbox) for r in regions]
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def plan_field_crop(
    field: str,
    value: Any,
    regions: Sequence[TextRegion],
    width: int,
    height: int,
) -> FieldCrop | None:
    """Caja de recorte del campo (con margen y acotada) o `None` si no se localiza."""
    selected = locate_field_regions(field, value, regions)
    if not selected:
        return None
    try:
        box = expand_bbox(union_bbox(selected), width, height)
    except ValueError:
        return None
    return FieldCrop(
        field=field,
        bbox=box,
        region_ids=tuple(r.region_id for r in selected),
        texts=tuple(str(r.text or "") for r in selected),
    )


def upscale_crop(crop: Any, *, target_side: int = DEFAULT_UPSCALE_SIDE) -> Any:
    """Recorte ampliado (LANCZOS) hasta `target_side` de lado mayor, como mucho x4."""
    from PIL import Image

    longest = max(crop.width, crop.height, 1)
    factor = min(MAX_UPSCALE_FACTOR, max(1.0, target_side / longest))
    if factor <= 1.0:
        return crop
    size = (max(1, round(crop.width * factor)), max(1, round(crop.height * factor)))
    return crop.resize(size, Image.Resampling.LANCZOS)


__all__ = [
    "FieldCrop",
    "expand_bbox",
    "locate_field_regions",
    "plan_field_crop",
    "union_bbox",
    "upscale_crop",
]
