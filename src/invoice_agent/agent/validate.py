"""Validacion estructural (JSON Schema 2020-12) y aritmetica de facturas."""

from __future__ import annotations

import copy
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_TOLERANCE = 0.02
# Campos minimos para dar una factura por extraida sin revision humana.
KEY_INVOICE_FIELDS = ("invoice_number", "issue_date", "total")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SCHEMA_RELATIVE_PATH = Path("data") / "schemas" / "invoice.json"
# Ruta relativa al paquete (checkout o zip con `src/` y `data/schemas/`).
_DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[3] / _SCHEMA_RELATIVE_PATH
SCHEMA_PATH_ENV_VAR = "INVOICE_SCHEMA_PATH"


def resolve_schema_path(schema_path: Path | str | None = None) -> Path:
    """Resuelve la ruta de `invoice.json`.

    Orden: argumento explicito; variable de entorno `INVOICE_SCHEMA_PATH` (si esta definida
    debe existir); ruta relativa al paquete; `Path.cwd() / data/schemas/invoice.json`
    (paquete instalado con pip y ejecutado desde la raiz del repo, p. ej. en Colab).
    """
    if schema_path is not None:
        return Path(schema_path).resolve()

    env_value = os.environ.get(SCHEMA_PATH_ENV_VAR, "").strip()
    if env_value:
        env_path = Path(env_value).expanduser()
        if not env_path.is_file():
            raise FileNotFoundError(f"{SCHEMA_PATH_ENV_VAR} no apunta a un archivo: {env_path}")
        return env_path.resolve()

    candidates = (_DEFAULT_SCHEMA_PATH, Path.cwd() / _SCHEMA_RELATIVE_PATH)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "no se encontro data/schemas/invoice.json; define "
        f"{SCHEMA_PATH_ENV_VAR} o ejecuta desde la raiz del repositorio. "
        f"Rutas probadas: {[str(c) for c in candidates]}"
    )


@dataclass(frozen=True)
class ValidationResult:
    """Resultado estructurado de validacion de una factura."""

    valid: bool
    schema_errors: list[str]
    arithmetic_errors: list[str]
    warnings: list[str]
    needs_review: bool

    def to_dict(self) -> dict[str, Any]:
        """Serializa el resultado en diccionario JSON-compatible."""
        return {
            "valid": self.valid,
            "schema_errors": list(self.schema_errors),
            "arithmetic_errors": list(self.arithmetic_errors),
            "warnings": list(self.warnings),
            "needs_review": self.needs_review,
        }


@lru_cache(maxsize=4)
def _load_schema(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _parse_iso_date(value: Any) -> date | None:
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _format_schema_error(error: Any) -> str:
    path = ".".join(str(part) for part in error.absolute_path)
    location = path if path else "<root>"
    return f"{location}: {error.message}"


def validate_invoice(
    invoice: Any,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    schema_path: Path | None = None,
) -> ValidationResult:
    """Valida una factura contra `data/schemas/invoice.json` y reglas aritmeticas."""
    from jsonschema import Draft202012Validator

    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("tolerance debe ser un numero finito >= 0")

    target_schema = resolve_schema_path(schema_path)
    schema = _load_schema(target_schema)
    validator = Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)

    schema_errors: list[str] = []
    arithmetic_errors: list[str] = []
    warnings: list[str] = []

    errors = sorted(validator.iter_errors(invoice), key=lambda err: list(err.absolute_path))
    errored_fields: set[str] = set()
    for err in errors:
        schema_errors.append(_format_schema_error(err))
        if err.absolute_path:
            errored_fields.add(".".join(str(part) for part in err.absolute_path))

    if not isinstance(invoice, Mapping):
        return ValidationResult(
            valid=False,
            schema_errors=schema_errors or ["<root>: la factura debe ser un objeto JSON"],
            arithmetic_errors=[],
            warnings=[],
            needs_review=True,
        )

    parsed_dates: dict[str, date] = {}
    for field_name in ("issue_date", "due_date"):
        if field_name in invoice and invoice[field_name] is not None:
            parsed = _parse_iso_date(invoice[field_name])
            if parsed is None:
                if field_name not in errored_fields:
                    schema_errors.append(
                        f"{field_name}: fecha ISO invalida ({invoice[field_name]!r})"
                    )
            else:
                parsed_dates[field_name] = parsed

    if "issue_date" in parsed_dates and "due_date" in parsed_dates:
        if parsed_dates["issue_date"] > parsed_dates["due_date"]:
            arithmetic_errors.append(
                f"issue_date ({parsed_dates['issue_date'].isoformat()}) "
                f"no puede ser posterior a due_date ({parsed_dates['due_date'].isoformat()})"
            )

    subtotal = invoice.get("subtotal") if _is_number(invoice.get("subtotal")) else None
    tax_total = invoice.get("tax_total") if _is_number(invoice.get("tax_total")) else None
    total = invoice.get("total") if _is_number(invoice.get("total")) else None

    if subtotal is not None and tax_total is not None and total is not None:
        expected_total = subtotal + tax_total
        if abs(expected_total - total) > tolerance:
            arithmetic_errors.append(
                f"subtotal ({subtotal:.4f}) + tax_total ({tax_total:.4f}) = "
                f"{expected_total:.4f} difiere de total ({total:.4f}) > {tolerance}"
            )
    elif subtotal is not None and total is not None and tax_total is None:
        if abs(subtotal - total) > tolerance:
            warnings.append("subtotal y total presentes sin tax_total; diferencia no verificable")

    line_items = invoice.get("line_items")
    if isinstance(line_items, list) and line_items:
        amounts: list[float] = []
        for idx, item in enumerate(line_items):
            if not isinstance(item, Mapping):
                continue
            qty = item.get("quantity")
            unit_price = item.get("unit_price")
            amount = item.get("amount")
            if _is_number(qty) and _is_number(unit_price) and _is_number(amount):
                if abs((qty * unit_price) - amount) > tolerance:
                    warnings.append(f"line_items[{idx}]: quantity * unit_price difiere de amount")
            if _is_number(amount):
                amounts.append(float(amount))

        if amounts and len(amounts) < len(line_items):
            warnings.append("algunos line_items no tienen amount numerico")
        elif len(amounts) == len(line_items):
            items_sum = sum(amounts)
            if subtotal is not None:
                if abs(items_sum - subtotal) > tolerance:
                    arithmetic_errors.append(
                        f"suma de line_items ({items_sum:.4f}) difiere de "
                        f"subtotal ({subtotal:.4f}) > {tolerance}"
                    )
            elif total is not None and tax_total is None:
                if abs(items_sum - total) > tolerance:
                    arithmetic_errors.append(
                        f"suma de line_items ({items_sum:.4f}) difiere de "
                        f"total ({total:.4f}) > {tolerance}"
                    )

    # Una factura vacia puede cumplir el esquema (solo exige document_id), pero sin los
    # campos clave no se puede dar por extraida: se marca para revision humana.
    missing_key_fields = [
        name
        for name in KEY_INVOICE_FIELDS
        if invoice.get(name) is None
        or (isinstance(invoice.get(name), str) and not invoice[name].strip())
    ]
    if missing_key_fields:
        warnings.append(f"faltan campos clave de factura: {', '.join(missing_key_fields)}")

    valid = not schema_errors and not arithmetic_errors
    return ValidationResult(
        valid=valid,
        schema_errors=schema_errors,
        arithmetic_errors=arithmetic_errors,
        warnings=warnings,
        needs_review=not valid or bool(missing_key_fields),
    )


def apply_validation(
    invoice: dict[str, Any],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    schema_path: Path | None = None,
) -> tuple[dict[str, Any], ValidationResult]:
    """Valida la factura y actualiza `extraction.needs_review` sobre una copia limpia."""
    updated = copy.deepcopy(invoice)
    result = validate_invoice(updated, tolerance=tolerance, schema_path=schema_path)
    if isinstance(updated, dict):
        extraction = updated.get("extraction")
        if extraction is None and "extraction" not in updated:
            updated["extraction"] = {"needs_review": result.needs_review}
        elif isinstance(extraction, dict):
            extraction["needs_review"] = result.needs_review
    return updated, result
