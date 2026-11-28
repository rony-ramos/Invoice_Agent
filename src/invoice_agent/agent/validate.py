"""Validacion estructural (JSON Schema 2020-12), aritmetica y fiscal de facturas.

- La aritmetica (`subtotal + tax_total == total`, `quantity * unit_price == amount` y la suma
  de `line_items`) se calcula con `Decimal(str(valor))`: `0.1 + 0.2 == 0.3` sin error de coma
  flotante. `NaN` e `Infinity` nunca entran en las cuentas.
- `fiscal_profile` agrega reglas opcionales por pais sobre `vendor.tax_id` y `currency`:
  `GEN` (sin reglas, por defecto), `PE` (RUC de SUNAT; PEN/USD) y `AR` (CUIT; ARS/USD).
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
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

# --- Perfiles fiscales opcionales ------------------------------------------------------------
FISCAL_PROFILES = ("GEN", "PE", "AR")
DEFAULT_FISCAL_PROFILE = "GEN"
_PROFILE_CURRENCIES = {"PE": frozenset({"PEN", "USD"}), "AR": frozenset({"ARS", "USD"})}
# RUC (SUNAT): 11 digitos; prefijo 10/15/17 (personas naturales y otros) o 20 (empresas).
_RUC_RE = re.compile(r"^(?:10|15|17|20)\d{9}$")
_RUC_WEIGHTS = (5, 4, 3, 2, 7, 6, 5, 4, 3, 2)
# CUIT (AFIP/ARCA): XX-XXXXXXXX-X o 11 digitos seguidos.
_CUIT_RE = re.compile(r"^(?:\d{2}-\d{8}-\d|\d{11})$")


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
    fiscal_errors: list[str] = field(default_factory=list)
    fiscal_profile: str = DEFAULT_FISCAL_PROFILE

    def to_dict(self) -> dict[str, Any]:
        """Serializa el resultado en diccionario JSON-compatible."""
        return {
            "valid": self.valid,
            "schema_errors": list(self.schema_errors),
            "arithmetic_errors": list(self.arithmetic_errors),
            "fiscal_errors": list(self.fiscal_errors),
            "warnings": list(self.warnings),
            "needs_review": self.needs_review,
            "fiscal_profile": self.fiscal_profile,
        }


@lru_cache(maxsize=4)
def _load_schema(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _to_decimal(value: Any) -> Decimal | None:
    """`Decimal(str(value))` exacto para numeros finitos; `None` para bool, NaN o Infinity."""
    if not _is_number(value):
        return None
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return result if result.is_finite() else None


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


def normalize_fiscal_profile(fiscal_profile: Any) -> str:
    """`GEN` | `PE` | `AR` (sin distinguir mayusculas); `None` o vacio -> `GEN`."""
    profile = str(fiscal_profile or DEFAULT_FISCAL_PROFILE).strip().upper()
    if profile not in FISCAL_PROFILES:
        raise ValueError(f"fiscal_profile debe ser uno de {', '.join(FISCAL_PROFILES)}")
    return profile


def ruc_check_digit_ok(ruc: str) -> bool:
    """Digito verificador modulo 11 de SUNAT de un RUC de 11 digitos."""
    if not (isinstance(ruc, str) and len(ruc) == 11 and ruc.isdigit()):
        return False
    weighted = sum(int(digit) * weight for digit, weight in zip(ruc, _RUC_WEIGHTS, strict=False))
    remainder = 11 - weighted % 11
    expected = {10: 0, 11: 1}.get(remainder, remainder)
    return int(ruc[10]) == expected


def _fiscal_checks(invoice: Mapping[str, Any], profile: str) -> tuple[list[str], list[str]]:
    """Errores y advertencias del perfil fiscal. `GEN` no aplica reglas por pais."""
    errors: list[str] = []
    warnings: list[str] = []
    if profile == "GEN":
        return errors, warnings

    vendor = invoice.get("vendor")
    raw_tax_id = vendor.get("tax_id") if isinstance(vendor, Mapping) else None
    tax_id = raw_tax_id.strip() if isinstance(raw_tax_id, str) else ""
    if tax_id:
        if profile == "PE":
            if not _RUC_RE.fullmatch(tax_id):
                errors.append(
                    "vendor.tax_id: RUC invalido (11 digitos que empiezan por 10, 15, 17 o 20)"
                )
            elif not ruc_check_digit_ok(tax_id):
                warnings.append("vendor.tax_id: el digito verificador del RUC (SUNAT) no cuadra")
        elif profile == "AR" and not _CUIT_RE.fullmatch(tax_id):
            errors.append("vendor.tax_id: CUIT invalido (XX-XXXXXXXX-X u 11 digitos)")

    currency = invoice.get("currency")
    allowed = _PROFILE_CURRENCIES[profile]
    if isinstance(currency, str) and currency.strip() and currency.strip() not in allowed:
        errors.append(
            f"currency: {currency!r} no es valida para el perfil {profile} "
            f"({', '.join(sorted(allowed))})"
        )
    return errors, warnings


def validate_invoice(
    invoice: Any,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    schema_path: Path | None = None,
    fiscal_profile: str = DEFAULT_FISCAL_PROFILE,
) -> ValidationResult:
    """Valida una factura contra `data/schemas/invoice.json`, reglas aritmeticas y fiscales.

    `fiscal_profile` (`GEN` | `PE` | `AR`) activa reglas por pais; con `GEN` (por defecto) el
    resultado es el mismo que antes de existir los perfiles.
    """
    from jsonschema import Draft202012Validator

    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("tolerance debe ser un numero finito >= 0")
    profile = normalize_fiscal_profile(fiscal_profile)
    tol = Decimal(str(tolerance))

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
            fiscal_profile=profile,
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

    # Aritmetica exacta en Decimal (sin errores de coma flotante; NaN/Infinity excluidos).
    subtotal = _to_decimal(invoice.get("subtotal"))
    tax_total = _to_decimal(invoice.get("tax_total"))
    total = _to_decimal(invoice.get("total"))

    if subtotal is not None and tax_total is not None and total is not None:
        expected_total = subtotal + tax_total
        if abs(expected_total - total) > tol:
            arithmetic_errors.append(
                f"subtotal ({subtotal:.4f}) + tax_total ({tax_total:.4f}) = "
                f"{expected_total:.4f} difiere de total ({total:.4f}) > {tolerance}"
            )
    elif subtotal is not None and total is not None and tax_total is None:
        if abs(subtotal - total) > tol:
            warnings.append("subtotal y total presentes sin tax_total; diferencia no verificable")

    line_items = invoice.get("line_items")
    if isinstance(line_items, list) and line_items:
        amounts: list[Decimal] = []
        for idx, item in enumerate(line_items):
            if not isinstance(item, Mapping):
                continue
            qty = _to_decimal(item.get("quantity"))
            unit_price = _to_decimal(item.get("unit_price"))
            amount = _to_decimal(item.get("amount"))
            if qty is not None and unit_price is not None and amount is not None:
                if abs((qty * unit_price) - amount) > tol:
                    warnings.append(f"line_items[{idx}]: quantity * unit_price difiere de amount")
            if amount is not None:
                amounts.append(amount)

        if amounts and len(amounts) < len(line_items):
            warnings.append("algunos line_items no tienen amount numerico")
        elif len(amounts) == len(line_items):
            items_sum = sum(amounts, Decimal(0))
            if subtotal is not None:
                if abs(items_sum - subtotal) > tol:
                    arithmetic_errors.append(
                        f"suma de line_items ({items_sum:.4f}) difiere de "
                        f"subtotal ({subtotal:.4f}) > {tolerance}"
                    )
            elif total is not None and tax_total is None:
                if abs(items_sum - total) > tol:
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

    fiscal_errors, fiscal_warnings = _fiscal_checks(invoice, profile)
    warnings.extend(fiscal_warnings)

    valid = not schema_errors and not arithmetic_errors and not fiscal_errors
    return ValidationResult(
        valid=valid,
        schema_errors=schema_errors,
        arithmetic_errors=arithmetic_errors,
        warnings=warnings,
        # Ante la duda fiscal (p. ej. digito verificador del RUC), revision humana.
        needs_review=not valid or bool(missing_key_fields) or bool(fiscal_warnings),
        fiscal_errors=fiscal_errors,
        fiscal_profile=profile,
    )


def apply_validation(
    invoice: dict[str, Any],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    schema_path: Path | None = None,
    fiscal_profile: str = DEFAULT_FISCAL_PROFILE,
) -> tuple[dict[str, Any], ValidationResult]:
    """Valida la factura y actualiza `extraction.needs_review` sobre una copia limpia."""
    updated = copy.deepcopy(invoice)
    result = validate_invoice(
        updated, tolerance=tolerance, schema_path=schema_path, fiscal_profile=fiscal_profile
    )
    if isinstance(updated, dict):
        extraction = updated.get("extraction")
        if extraction is None and "extraction" not in updated:
            updated["extraction"] = {"needs_review": result.needs_review}
        elif isinstance(extraction, dict):
            extraction["needs_review"] = result.needs_review
    return updated, result
