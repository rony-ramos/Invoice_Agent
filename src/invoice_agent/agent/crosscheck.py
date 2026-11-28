"""Verificacion cruzada de campos clave contra la evidencia OCR/TrOCR.

El LLM (de texto o con vision) y los motores OCR/TrOCR son lectores independientes. Un campo
clave (`invoice_number`, `issue_date`, `total`) solo se considera *respaldado* si su valor
aparece en el texto que leyeron los motores locales. Un valor sin respaldo no se descarta: la
factura se marca `needs_review` para que la revise una persona.

El objetivo es la precision de la autoaceptacion: en DS-03 el VLM leyo `058` en vez de `9518`
y `0268` en vez de `9268` sin marcar revision. Ambos valores carecen de respaldo OCR.

Reglas (conservadoras: ante la duda, revision humana):

- `invoice_number`: debe coincidir con un token completo del texto (o con 2-3 tokens
  consecutivos, o con una parte separada por `-`/`/`/`.`), tras normalizar mayusculas, quitar
  separadores y unificar las confusiones OCR `O->0` e `I/L->1`. Nunca basta una subcadena:
  `518` no queda respaldado por `9518`.
  Las etiquetas de numeracion (`N.º`, `Nº`, `Nro.`, `No.`) delante del identificador se
  ignoran: `Nro.F001-00123` respalda `F001-00123`.
- `total`: algun importe del texto debe coincidir con una tolerancia de 0.01. En tokens con
  evidencia numerica (al menos un digito y forma de monto) se corrigen los homografos OCR
  `S/s->5`, `O/o->0`, `I/l->1` (`SOS.4S` -> 505.45). Nunca se tocan palabras (`SOLES`,
  `SAC`, `S/N`) ni series con guion (`S001-0010`).
- `issue_date`: alguna fecha del texto debe coincidir, aceptando ambas lecturas DD/MM y MM/DD,
  anos de 2 digitos (`15-5-26`; `00-69` -> `2000-2069`, `70-99` -> `1970-1999`) y meses por
  nombre en ingles o espanol.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

from invoice_agent.agent.agent import _find_dates, _parse_amount

KEY_FIELDS = ("invoice_number", "issue_date", "total")
AMOUNT_TOLERANCE = 0.01
MAX_TOKEN_WINDOW = 3

_CONFUSABLES = str.maketrans({"O": "0", "I": "1", "L": "1"})
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-/.][A-Za-z0-9]+)*")
_PART_SPLIT_RE = re.compile(r"[-/.]")
_AMOUNT_RE = re.compile(
    r"(?<![\d.,])(\d{1,3}(?:[,.\s]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)(?![\d])"
)
_MONTHS = {
    "jan": 1, "ene": 1, "feb": 2, "mar": 3, "apr": 4, "abr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "ago": 8, "sep": 9, "set": 9, "oct": 10, "nov": 11, "dec": 12,
    "dic": 12,
}  # fmt: skip
_DAY_MONTH_NAME_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s*(?:de\s+)?([a-z]{3})[a-z]*\.?,?\s*(?:de\s+|del\s+)?(\d{4})\b",
    re.IGNORECASE,
)
_YMD_SLASH_RE = re.compile(r"\b(\d{4})[/.](\d{1,2})[/.](\d{1,2})\b")
# Fecha numerica con ano de 2 digitos (`15-5-26`, `15/05/26`), mismo separador en ambos lados
# y sin formar parte de un numero mayor (`15/05/2026` lo cubren las reglas de 4 digitos).
_SHORT_YEAR_DATE_RE = re.compile(r"(?<![\d/.\-])(\d{1,2})([/.\-])(\d{1,2})\2(\d{2})(?![\d/.\-])")
SHORT_YEAR_PIVOT = 70  # 00-69 -> 2000-2069; 70-99 -> 1970-1999

# Homografos OCR en importes: solo dentro de tokens con digitos y forma de monto. El token no
# puede pegarse a letras/digitos ni a un guion (series `S001-0010`) ni seguir con `/` (`S/N`).
_AMOUNT_HOMOGRAPHS = str.maketrans({"S": "5", "s": "5", "O": "0", "o": "0", "I": "1", "l": "1"})
_HOMOGRAPH_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9.,\-])([0-9SsOoIl]+(?:[.,][0-9SsOoIl]+)*)(?![A-Za-z0-9\-/]|[.,][A-Za-z0-9])"
)
_AMOUNT_SHAPE_RE = re.compile(r"\d{1,3}(?:[,.]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?")

# Etiquetas de numeracion delante del identificador: `N.º`, `Nº`, `N°`, `Nro.`, `No.`, `Num.`.
_NUMBER_LABEL_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:n\s*\.?\s*[º°ª]\.?|nro\b\.?|n[uú]m\b\.?|no\.)\s*",
    re.IGNORECASE,
)


def normalize_identifier(value: Any) -> str:
    """Mayusculas, solo alfanumericos y confusiones OCR unificadas (`O->0`, `I/L->1`)."""
    text = "".join(ch for ch in str(value).upper() if ch.isalnum())
    return text.translate(_CONFUSABLES)


def _identifier_candidates(texts: Iterable[str]) -> set[str]:
    tokens: list[str] = []
    for text in texts:
        tokens.extend(_TOKEN_RE.findall(text))
        # Variante sin etiquetas de numeracion: `Nro.F001-00123` -> `F001-00123`. Solo anade
        # candidatos completos; nunca subcadenas de un token.
        stripped = _NUMBER_LABEL_RE.sub(" ", text)
        if stripped != text:
            tokens.extend(_TOKEN_RE.findall(stripped))
    candidates: set[str] = set()
    for i, token in enumerate(tokens):
        candidates.add(normalize_identifier(token))
        candidates.update(normalize_identifier(part) for part in _PART_SPLIT_RE.split(token))
        for size in range(2, MAX_TOKEN_WINDOW + 1):
            if i + size <= len(tokens):
                candidates.add(normalize_identifier("".join(tokens[i : i + size])))
    candidates.discard("")
    return candidates


def _homograph_amounts(text: str) -> list[float]:
    """Importes de tokens con homografos OCR (`SOS.4S` -> 505.45), con criterio conservador."""
    found: list[float] = []
    for match in _HOMOGRAPH_TOKEN_RE.finditer(text):
        token = match.group(1)
        if not any(ch.isdigit() for ch in token) or token.isdigit():
            continue  # sin evidencia numerica, o ya cubierto por `_AMOUNT_RE`
        if not any(ch in "SsOoIl" for ch in token):
            continue
        mapped = token.translate(_AMOUNT_HOMOGRAPHS)
        if not _AMOUNT_SHAPE_RE.fullmatch(mapped):
            continue
        value = _parse_amount(mapped)
        if value is not None and math.isfinite(value):
            found.append(value)
    return found


def _amounts(texts: Iterable[str]) -> list[float]:
    found: list[float] = []
    for text in texts:
        for match in _AMOUNT_RE.finditer(text):
            value = _parse_amount(match.group(1))
            if value is not None and math.isfinite(value):
                found.append(value)
        found.extend(_homograph_amounts(text))
    return found


def _safe_date(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _dates(texts: Iterable[str]) -> set[str]:
    found: set[str] = set()
    for text in texts:
        for prefer_day_first in (True, False):
            found.update(iso for _, iso in _find_dates(text, prefer_day_first=prefer_day_first))
        for m in _DAY_MONTH_NAME_RE.finditer(text):
            month = _MONTHS.get(m.group(2).lower()[:3])
            if month:
                iso = _safe_date(int(m.group(3)), month, int(m.group(1)))
                if iso:
                    found.add(iso)
        for m in _YMD_SLASH_RE.finditer(text):
            iso = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if iso:
                found.add(iso)
        for m in _SHORT_YEAR_DATE_RE.finditer(text):
            first, second, yy = int(m.group(1)), int(m.group(3)), int(m.group(4))
            year = 2000 + yy if yy < SHORT_YEAR_PIVOT else 1900 + yy
            for day, month in ((first, second), (second, first)):
                iso = _safe_date(year, month, day)
                if iso:
                    found.add(iso)
    return found


def _is_supported(name: str, value: Any, texts: list[str]) -> bool:
    if name == "invoice_number":
        target = normalize_identifier(value)
        return bool(target) and target in _identifier_candidates(texts)
    if name == "total":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return any(abs(amount - float(value)) <= AMOUNT_TOLERANCE for amount in _amounts(texts))
    if name == "issue_date":
        return isinstance(value, str) and value in _dates(texts)
    return False


def cross_check_invoice(
    invoice: Mapping[str, Any],
    texts: Iterable[str],
    *,
    fields: Iterable[str] = KEY_FIELDS,
) -> dict[str, Any]:
    """Compara los campos clave de `invoice` con el texto de los motores locales.

    Devuelve `{"fields": {campo: {"value", "supported"}}, "unsupported": [...],
    "all_supported": bool}`. Los campos ausentes en la factura no se evaluan (la validacion
    ya marca revision por campos clave faltantes).
    """
    corpus = [t for t in texts if isinstance(t, str) and t.strip()]
    report: dict[str, dict[str, Any]] = {}
    unsupported: list[str] = []
    for name in fields:
        if name not in invoice or invoice[name] in (None, ""):
            continue
        supported = _is_supported(name, invoice[name], corpus)
        report[name] = {"value": invoice[name], "supported": supported}
        if not supported:
            unsupported.append(name)
    return {"fields": report, "unsupported": unsupported, "all_supported": not unsupported}


__all__ = ["KEY_FIELDS", "cross_check_invoice", "normalize_identifier"]
