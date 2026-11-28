"""Puntuacion por campo para DS-03 (Invoice Extraction Benchmark).

Dos juegos de reglas, ambos puros (sin E/S):

- `official`: reimplementacion propia de las reglas documentadas en `scorer/score.py` del
  benchmark (revision `446bab08...`). No se importa ni ejecuta su codigo.
    * invoice_number: igualdad tras normalizar (ASCII, mayusculas, sin espacios/`#`/`:` y sin la
      etiqueta inicial "Invoice No:", "No.", ...). Si el documento no imprime numero, solo es
      correcto dejarlo vacio.
    * invoice_date: la fecha ISO.
    * dinero (total, subtotal, tax): exacto al centavo (|dif| < 0.005); se informa aparte la banda
      de +-1 centimo. `tax` ausente cuenta como 0 si la referencia es 0.
    * currency: codigo ISO.
    Solo se puntuan los campos listados en `expected["scored"]`.
- `m3`: las reglas de `field_matches` del notebook 03 (banda de 0.01 en el total y campos sin
  referencia excluidos), para comparar con las cifras M3 publicadas.

El esquema del agente usa `issue_date` y `tax_total`; aqui se mapean a `invoice_date` y `tax`.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping
from typing import Any

KEY_FIELDS = ("invoice_number", "invoice_date", "total")
SECONDARY_FIELDS = ("currency", "subtotal", "tax")
CENT = 0.005
BAND = 0.0101

_EMPTY = frozenset({"", "n/a", "na", "none", "null", "unknown", "-"})
_NUMBER_LABEL_RE = re.compile(
    r"^(?:(?:TAX\s+)?INVOICE\s*(?:NO\.?|NUMBER|#)?|NO\.?)\s*[:#]?\s+(?=\S)"
)
_ISO_PREFIX_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")


def prediction_fields(invoice: Mapping[str, Any] | None) -> dict[str, Any]:
    """Campos del agente con los nombres del benchmark."""
    invoice = invoice or {}
    return {
        "invoice_number": invoice.get("invoice_number"),
        "invoice_date": invoice.get("issue_date"),
        "total": invoice.get("total"),
        "currency": invoice.get("currency"),
        "subtotal": invoice.get("subtotal"),
        "tax": invoice.get("tax_total"),
    }


# --- reglas oficiales ------------------------------------------------------------------------


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def normalize_number_official(value: Any) -> str:
    if value is None:
        return ""
    text = _ascii(str(value)).upper().strip()
    text = _NUMBER_LABEL_RE.sub("", text)
    text = re.sub(r"[\s#:]", "", text)
    return "" if text.lower() in _EMPTY else text


def normalize_date_official(value: Any) -> str | None:
    if value is None or value == "":
        return None
    match = _ISO_PREFIX_RE.match(str(value).strip())
    return match.group(0) if match else str(value).strip()


def _to_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        try:
            number = float(str(value).replace(",", "").replace(" ", ""))
        except ValueError:
            return None
    return number if math.isfinite(number) else None


def _money(got: Any, expected: Any, *, none_is_zero: bool = False) -> dict[str, Any]:
    value = _to_number(got)
    if value is None and none_is_zero:
        value = 0.0
    if value is None or expected is None:
        return {"correct": False, "within_band": False}
    diff = abs(value - float(expected))
    return {"correct": diff < CENT, "within_band": diff <= BAND}


def score_official(
    expected: Mapping[str, Any], invoice: Mapping[str, Any] | None
) -> dict[str, dict[str, Any]]:
    """`{campo: {"correct": bool, ...}}` para los campos clave y secundarios puntuados."""
    pred = prediction_fields(invoice)
    scored = set(expected.get("scored") or (*KEY_FIELDS, *SECONDARY_FIELDS))
    out: dict[str, dict[str, Any]] = {}
    for name in (*KEY_FIELDS, *SECONDARY_FIELDS):
        if name not in scored:
            continue
        if name == "invoice_number":
            e = normalize_number_official(expected.get("invoice_number"))
            g = normalize_number_official(pred["invoice_number"])
            out[name] = {"correct": e == g, "printed": bool(e)}
        elif name == "invoice_date":
            out[name] = {
                "correct": expected.get("invoice_date") == normalize_date_official(pred[name])
            }
        elif name == "currency":
            e = str(expected.get("currency") or "").strip().upper() or None
            g = str(pred["currency"] or "").strip().upper() or None
            out[name] = {"correct": e == g}
        else:
            out[name] = _money(
                pred[name],
                expected.get(name),
                none_is_zero=(name == "tax" and not expected.get(name)),
            )
    return out


# --- reglas M3 (notebook 03) ---------------------------------------------------------------


def _normalize_number_m3(value: Any) -> str:
    text = re.sub(r"\s+", "", str(value)).upper().lstrip("#")
    return re.sub(r"^(NO\.?|N[O0º°]\.?|NUMBER:?|INVOICE:?)", "", text)


def _parse_amount_m3(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = re.sub(r"[^\d,.\-]", "", str(value))
    if "," in text and "." in text:
        text = (
            text.replace(".", "").replace(",", ".")
            if text.rfind(",") > text.rfind(".")
            else text.replace(",", "")
        )
    elif "," in text:
        text = text.replace(",", ".") if len(text.rsplit(",", 1)[1]) == 2 else text.replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def score_m3(
    expected: Mapping[str, Any], invoice: Mapping[str, Any] | None
) -> dict[str, bool | None]:
    """Reglas de `field_matches` del notebook 03: None si la referencia no trae el campo."""
    pred = prediction_fields(invoice)
    exp_num, exp_date, exp_total = (
        expected.get("invoice_number"),
        expected.get("invoice_date"),
        expected.get("total"),
    )
    pn, pdate, pt = pred["invoice_number"], pred["invoice_date"], pred["total"]
    out: dict[str, bool | None] = {}
    out["invoice_number"] = (
        None
        if exp_num in (None, "")
        else pn not in (None, "") and _normalize_number_m3(pn) == _normalize_number_m3(exp_num)
    )
    out["invoice_date"] = (
        None if not exp_date else isinstance(pdate, str) and pdate[:10] == exp_date
    )
    if exp_total is None:
        out["total"] = None
    else:
        value = _parse_amount_m3(pt)
        out["total"] = value is not None and abs(value - float(exp_total)) <= 0.01
    return out


def key_fields_correct(official: Mapping[str, Mapping[str, Any]]) -> bool:
    """True si todos los campos clave puntuados son correctos (reglas oficiales)."""
    keyed = [official[name]["correct"] for name in KEY_FIELDS if name in official]
    return bool(keyed) and all(keyed)


__all__ = [
    "KEY_FIELDS",
    "SECONDARY_FIELDS",
    "key_fields_correct",
    "normalize_number_official",
    "prediction_fields",
    "score_m3",
    "score_official",
]
