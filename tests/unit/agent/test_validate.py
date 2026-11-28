"""Pruebas unitarias para validacion de facturas (`agent.validate`)."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pytest

import invoice_agent.agent.validate as validate_module
from invoice_agent.agent.validate import (
    SCHEMA_PATH_ENV_VAR,
    apply_validation,
    resolve_schema_path,
    validate_invoice,
)


def _sample_invoice() -> dict:
    return {
        "document_id": "doc-001",
        "source_dataset_id": "DS-03",
        "document_type": "invoice",
        "language": "es",
        "invoice_number": "F001-00042",
        "issue_date": "2026-05-01",
        "due_date": "2026-05-30",
        "currency": "PEN",
        "vendor": {
            "name": "Servicios Andinos S.A.C.",
            "tax_id": "20123456789",
            "address": "Av. Javier Prado 123, Lima",
        },
        "customer": {
            "name": "Comercial Norte S.R.L.",
            "tax_id": "20987654321",
        },
        "line_items": [
            {
                "description": "Consultoria tecnica",
                "quantity": 2,
                "unit_price": 30.0,
                "amount": 60.0,
            },
            {
                "description": "Soporte mensual",
                "quantity": 1,
                "unit_price": 40.0,
                "amount": 40.0,
            },
        ],
        "subtotal": 100.0,
        "tax_total": 18.0,
        "total": 118.0,
        "extraction": {
            "engine": "rapidocr+trocr-e01",
            "confidence": 0.91,
        },
    }


def test_valid_invoice_passes_schema_and_arithmetic() -> None:
    invoice = _sample_invoice()
    original = copy.deepcopy(invoice)

    updated, result = apply_validation(invoice)
    assert invoice == original  # no muta la entrada
    assert result.valid is True
    assert result.needs_review is False
    assert result.schema_errors == []
    assert result.arithmetic_errors == []
    assert updated["extraction"]["needs_review"] is False


def test_inconsistent_total_is_rejected_and_marks_needs_review() -> None:
    invoice = _sample_invoice()
    invoice["total"] = 125.0  # 100 + 18 != 125

    updated, result = apply_validation(invoice)
    assert result.valid is False
    assert result.needs_review is True
    assert result.arithmetic_errors
    assert updated["extraction"]["needs_review"] is True


def test_arithmetic_tolerance_allows_small_rounding_difference() -> None:
    invoice = _sample_invoice()
    invoice["total"] = 118.015  # diferencia 0.015 <= 0.02
    assert validate_invoice(invoice).valid is True

    invoice["total"] = 118.03  # diferencia 0.03 > 0.02
    bad = validate_invoice(invoice)
    assert bad.valid is False
    assert bad.needs_review is True


def test_line_items_sum_inconsistency_against_subtotal_and_total() -> None:
    invoice = _sample_invoice()
    invoice["line_items"][0]["amount"] = 50.0  # suma = 90 != subtotal 100
    res_sub = validate_invoice(invoice)
    assert res_sub.valid is False
    assert res_sub.needs_review is True
    assert any("subtotal" in err for err in res_sub.arithmetic_errors)

    # Sin subtotal ni tax_total, la suma de line_items se compara contra total
    invoice_no_sub = {
        "document_id": "doc-002",
        "line_items": [{"description": "Item", "amount": 40.0}],
        "total": 50.0,
    }
    res_tot = validate_invoice(invoice_no_sub)
    assert res_tot.valid is False
    assert res_tot.needs_review is True
    assert any("total" in err for err in res_tot.arithmetic_errors)


def test_inverted_or_invalid_dates_are_rejected() -> None:
    invoice = _sample_invoice()
    invoice["issue_date"] = "2026-06-15"
    invoice["due_date"] = "2026-06-01"
    inverted = validate_invoice(invoice)
    assert inverted.valid is False
    assert inverted.needs_review is True
    assert inverted.arithmetic_errors

    invoice_bad_fmt = _sample_invoice()
    invoice_bad_fmt["issue_date"] = "2026-02-30"
    bad_date = validate_invoice(invoice_bad_fmt)
    assert bad_date.valid is False
    assert bad_date.schema_errors


def test_additional_properties_false_rejects_extra_fields() -> None:
    for patch in (
        {"unexpected_root": 1},
        {"vendor": {"name": "ACME", "extra_vendor": "x"}},
        {"line_items": [{"description": "A", "amount": 100.0, "discount": 5.0}]},
        {"extraction": {"engine": "ocr", "raw_text": "forbidden"}},
    ):
        invoice = _sample_invoice()
        invoice.update(patch)
        result = validate_invoice(invoice)
        assert result.valid is False
        assert result.needs_review is True
        assert result.schema_errors


def test_invoice_without_key_fields_is_valid_but_needs_review() -> None:
    empty = {
        "document_id": "doc-empty",
        "document_type": "invoice",
        "extraction": {"engine": "rapidocr", "confidence": 0.8, "needs_review": False},
    }
    updated, result = apply_validation(empty)
    assert result.valid is True
    assert result.schema_errors == []
    assert result.needs_review is True
    assert any(
        "faltan campos clave de factura" in w
        and all(f in w for f in ("invoice_number", "issue_date", "total"))
        for w in result.warnings
    )
    assert updated["extraction"]["needs_review"] is True


def test_blank_key_field_counts_as_missing() -> None:
    invoice = _sample_invoice()
    invoice["invoice_number"] = "   "
    result = validate_invoice(invoice)
    assert result.valid is True
    assert result.needs_review is True
    assert any("invoice_number" in w for w in result.warnings)
    assert not any("issue_date" in w for w in result.warnings)


def test_boolean_in_numeric_field_is_rejected_safely() -> None:
    invoice = _sample_invoice()
    invoice["subtotal"] = True
    result = validate_invoice(invoice)
    assert result.valid is False
    assert result.schema_errors


def test_schema_path_package_default_env_override_and_cwd_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    package_schema = validate_module._DEFAULT_SCHEMA_PATH
    monkeypatch.delenv(SCHEMA_PATH_ENV_VAR, raising=False)
    assert resolve_schema_path() == package_schema.resolve()

    # Variable de entorno explicita (p. ej. Colab con el paquete instalado).
    custom = tmp_path / "custom" / "invoice.json"
    custom.parent.mkdir()
    shutil.copy(package_schema, custom)
    monkeypatch.setenv(SCHEMA_PATH_ENV_VAR, str(custom))
    assert resolve_schema_path() == custom.resolve()
    assert validate_invoice(_sample_invoice()).valid is True

    monkeypatch.setenv(SCHEMA_PATH_ENV_VAR, str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError, match=SCHEMA_PATH_ENV_VAR):
        resolve_schema_path()

    # Paquete sin data/schemas (instalado con pip): respaldo en Path.cwd().
    monkeypatch.delenv(SCHEMA_PATH_ENV_VAR)
    monkeypatch.setattr(validate_module, "_DEFAULT_SCHEMA_PATH", tmp_path / "no" / "invoice.json")
    repo_root = tmp_path / "repo"
    (repo_root / "data" / "schemas").mkdir(parents=True)
    shutil.copy(package_schema, repo_root / "data" / "schemas" / "invoice.json")
    monkeypatch.chdir(repo_root)
    assert resolve_schema_path() == (repo_root / "data" / "schemas" / "invoice.json").resolve()

    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="invoice.json"):
        resolve_schema_path()

    # El argumento explicito siempre gana.
    assert resolve_schema_path(custom) == custom.resolve()


# --- Aritmetica exacta (Decimal) ------------------------------------------------------------


def _minimal(**fields: object) -> dict:
    return {"document_id": "doc-dec", "invoice_number": "F1", "issue_date": "2026-05-01", **fields}


def test_decimal_arithmetic_has_no_float_error_even_with_zero_tolerance() -> None:
    assert 0.1 + 0.2 != 0.3  # coma flotante binaria
    result = validate_invoice(_minimal(subtotal=0.1, tax_total=0.2, total=0.3), tolerance=0)
    assert result.valid is True
    assert result.arithmetic_errors == []


def test_decimal_line_items_sum_and_products_are_exact() -> None:
    invoice = _minimal(
        line_items=[
            {"description": "a", "quantity": 3, "unit_price": 0.1, "amount": 0.3},
            {"description": "b", "quantity": 1, "unit_price": 0.2, "amount": 0.2},
        ],
        subtotal=0.5,
        tax_total=0.09,
        total=0.59,
    )
    result = validate_invoice(invoice, tolerance=0)
    assert result.valid is True
    assert result.warnings == []


def test_decimal_still_detects_real_differences() -> None:
    result = validate_invoice(_minimal(subtotal=0.1, tax_total=0.2, total=0.31), tolerance=0)
    assert result.valid is False
    assert "0.3000" in result.arithmetic_errors[0]
    assert validate_invoice(_minimal(subtotal=100.0, tax_total=18.0, total=118.02)).valid


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_amounts_never_enter_the_arithmetic(bad: float) -> None:
    from invoice_agent.agent.validate import _to_decimal

    assert _to_decimal(bad) is None
    assert _to_decimal(True) is None
    result = validate_invoice(_minimal(subtotal=bad, tax_total=1.0, total=2.0))
    assert result.arithmetic_errors == []


def test_default_tolerance_is_unchanged() -> None:
    assert validate_module.DEFAULT_TOLERANCE == 0.02


# --- Perfiles fiscales ----------------------------------------------------------------------


def _pe(tax_id: str | None = "20000000001", currency: str | None = "PEN") -> dict:
    invoice = _minimal(total=10.0)
    if tax_id is not None:
        invoice["vendor"] = {"name": "Proveedor ficticio", "tax_id": tax_id}
    if currency is not None:
        invoice["currency"] = currency
    return invoice


def test_gen_profile_is_the_default_and_applies_no_country_rules() -> None:
    invoice = _pe(tax_id="ABC", currency="EUR")
    default = validate_invoice(invoice)
    explicit = validate_invoice(invoice, fiscal_profile="GEN")
    assert default.to_dict() == explicit.to_dict()
    assert default.valid is True and default.fiscal_errors == []
    assert default.to_dict()["fiscal_profile"] == "GEN"


@pytest.mark.parametrize("ruc", ["20000000001", "10000000006", "20131312955"])
def test_pe_profile_accepts_valid_ruc(ruc: str) -> None:
    from invoice_agent.agent.validate import ruc_check_digit_ok

    assert ruc_check_digit_ok(ruc)
    result = validate_invoice(_pe(tax_id=ruc), fiscal_profile="PE")
    assert result.valid is True
    assert result.needs_review is False
    assert result.fiscal_errors == []


@pytest.mark.parametrize("ruc", ["30000000001", "2000000000", "200000000011", "2000000000A"])
def test_pe_profile_rejects_malformed_ruc(ruc: str) -> None:
    result = validate_invoice(_pe(tax_id=ruc), fiscal_profile="pe")
    assert result.valid is False
    assert result.needs_review is True
    assert any("RUC invalido" in err for err in result.fiscal_errors)


def test_pe_profile_warns_on_ruc_check_digit_mismatch() -> None:
    result = validate_invoice(_pe(tax_id="20000000002"), fiscal_profile="PE")
    assert result.valid is True
    assert result.needs_review is True
    assert any("digito verificador" in w for w in result.warnings)


@pytest.mark.parametrize(("currency", "valid"), [("PEN", True), ("USD", True), ("EUR", False)])
def test_pe_profile_currency(currency: str, valid: bool) -> None:
    result = validate_invoice(_pe(currency=currency), fiscal_profile="PE")
    assert result.valid is valid
    assert bool(result.fiscal_errors) is not valid


def test_pe_profile_skips_absent_fields() -> None:
    result = validate_invoice(_pe(tax_id=None, currency=None), fiscal_profile="PE")
    assert result.valid is True and result.fiscal_errors == []


@pytest.mark.parametrize(
    ("tax_id", "currency", "valid"),
    [
        ("20-12345678-6", "ARS", True),
        ("20123456786", "USD", True),
        ("20-1234567-86", "ARS", False),
        ("2012345678", "ARS", False),
        ("20-12345678-6", "PEN", False),
    ],
)
def test_ar_profile_validates_cuit_and_currency(tax_id: str, currency: str, valid: bool) -> None:
    result = validate_invoice(_pe(tax_id=tax_id, currency=currency), fiscal_profile="AR")
    assert result.valid is valid
    assert result.to_dict()["fiscal_profile"] == "AR"


def test_unknown_fiscal_profile_is_rejected() -> None:
    with pytest.raises(ValueError, match="fiscal_profile"):
        validate_invoice(_pe(), fiscal_profile="MX")


def test_apply_validation_propagates_fiscal_profile() -> None:
    updated, result = apply_validation(_pe(tax_id="123"), fiscal_profile="PE")
    assert result.valid is False
    assert updated["extraction"]["needs_review"] is True
    untouched, gen = apply_validation(_pe(tax_id="123"))
    assert gen.valid is True
