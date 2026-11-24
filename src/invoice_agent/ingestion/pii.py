"""Deteccion y etiquetado de posibles datos personales (PII) en texto de muestras reales.

Solo cuenta coincidencias por categoria: NUNCA conserva ni registra el texto
coincidente. Las imagenes no se analizan aqui (`not_assessed`): detectar PII en
imagenes requiere OCR y revision humana.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_INTL = re.compile(r"(?<![\w+])\+\d[\d\s().-]{7,17}\d")
_PHONE_PAREN = re.compile(r"\(\d{2,4}\)[\s.-]?\d{3}[\s.-]?\d{3,4}")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _iban_ok(candidate: str) -> bool:
    rearranged = candidate[4:] + candidate[:4]
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(numeric) % 97 == 1


@dataclass
class PiiScan:
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def status(self) -> str:
        return "detected" if self.total else "none_detected"

    def merge(self, other: PiiScan) -> None:
        for key, value in other.counts.items():
            self.counts[key] = self.counts.get(key, 0) + value

    def as_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "counts": dict(sorted(self.counts.items())),
            "method": "regex_v1",
        }


def scan_text(text: str) -> PiiScan:
    """Cuenta posibles emails, telefonos, tarjetas (Luhn) e IBAN (mod 97)."""
    scan = PiiScan()

    def bump(name: str, amount: int) -> None:
        if amount:
            scan.counts[name] = scan.counts.get(name, 0) + amount

    bump("email", len(_EMAIL.findall(text)))
    bump("phone", len(_PHONE_INTL.findall(text)) + len(_PHONE_PAREN.findall(text)))
    cards = 0
    for match in _CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            cards += 1
    bump("payment_card", cards)
    ibans = sum(1 for m in _IBAN.finditer(text) if _iban_ok(m.group()))
    bump("iban", ibans)
    return scan


NOT_ASSESSED = {"status": "not_assessed", "counts": {}, "method": "none"}
