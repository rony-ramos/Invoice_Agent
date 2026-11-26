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
