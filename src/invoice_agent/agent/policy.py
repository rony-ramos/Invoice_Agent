"""Politica determinista de ruteo OCR -> HTR por umbral de confianza."""

from __future__ import annotations

import inspect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from invoice_agent.agent.engines import Recognition, TextRegion

DEFAULT_CONFIDENCE_THRESHOLD = 0.75


@dataclass(frozen=True)
class RoutingPolicy:
    """Selecciona regiones de baja confianza o vacias para relectura con TrOCR."""

    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.confidence_threshold)
            or self.confidence_threshold < 0.0
            or self.confidence_threshold > 1.0
        ):
            raise ValueError("confidence_threshold debe estar en [0.0, 1.0]")

    def should_reread(self, text: str, confidence: float) -> bool:
        """Devuelve True si la region esta vacia o por debajo del umbral."""
        if not isinstance(text, str) or not text.strip():
            return True
        if not math.isfinite(confidence):
            return True
        return confidence < self.confidence_threshold

    def select_regions(self, regions: Sequence[TextRegion]) -> list[TextRegion]:
        """Filtra las regiones candidatas a relectura HTR."""
        return [r for r in regions if self.should_reread(r.text, r.confidence)]

    def select_region_ids(self, regions: Sequence[TextRegion]) -> list[str]:
        """Devuelve los identificadores de regiones candidatas a relectura HTR."""
        return [r.region_id for r in self.select_regions(regions)]


def _invoke_htr(htr_engine: Any, image: Any) -> Recognition:
    if hasattr(htr_engine, "recognize") and callable(htr_engine.recognize):
        fn = htr_engine.recognize
    elif callable(htr_engine):
        fn = htr_engine
    else:
        raise TypeError("htr_engine debe exponer .recognize(...) o ser invocable")

    if image is not None:
        return fn(image)

    params = [
        p
        for p in inspect.signature(fn).parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        and p.default is inspect.Parameter.empty
    ]
    if not params:
        return fn()
    return fn(image)


def route_line(
    ocr_rec: Recognition,
    htr_engine: Any,
    image: Any = None,
    *,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> Recognition:
    """Rutea una linea entre el resultado OCR y el motor HTR segun el umbral."""
    policy = RoutingPolicy(confidence_threshold=threshold)
    if not policy.should_reread(ocr_rec.text, ocr_rec.confidence):
        return ocr_rec
    return _invoke_htr(htr_engine, image)
