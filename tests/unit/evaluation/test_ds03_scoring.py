"""Pruebas de las reglas de puntuacion DS-03 (oficial y M3)."""

from __future__ import annotations

import pytest

from invoice_agent.evaluation.ds03_scoring import (
    key_fields_correct,
    normalize_number_official,
    prediction_fields,
    score_m3,
    score_official,
)

EXPECTED = {
    "invoice_number": "ACM-100145",
    "invoice_date": "2024-03-12",
    "currency": "USD",
    "subtotal": 346.5,
    "tax": 25.99,
    "total": 372.49,
    "scored": [
        "vendor_name",
        "invoice_number",
        "invoice_date",
        "currency",
        "subtotal",
        "tax",
        "total",
    ],
}


def _invoice(**overrides):
    base = {
        "invoice_number": "ACM-100145",
        "issue_date": "2024-03-12",
        "currency": "USD",
        "subtotal": 346.5,
        "tax_total": 25.99,
        "total": 372.49,
    }
    base.update(overrides)
    return base


def test_prediction_fields_maps_agent_names():
    pred = prediction_fields(_invoice())
    assert pred["invoice_date"] == "2024-03-12"
    assert pred["tax"] == 25.99
    assert prediction_fields(None)["total"] is None


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("Invoice No: ACM-100145", "ACM-100145"),
        ("INVOICE # 77", "77"),
        ("No. 12 34", "1234"),
        ("#A-1", "A-1"),
        ("n/a", ""),
        (None, ""),
        ("Fáctura-Ñ1", "FACTURA-N1"),
    ],
)
def test_normalize_number_official(raw, normalized):
    assert normalize_number_official(raw) == normalized


def test_perfect_prediction_is_fully_correct():
    official = score_official(EXPECTED, _invoice())
    assert set(official) == {
        "invoice_number",
        "invoice_date",
        "total",
        "currency",
        "subtotal",
        "tax",
    }
    assert all(item["correct"] for item in official.values())
    assert key_fields_correct(official)


def test_money_must_match_to_the_cent_and_band_is_reported_apart():
    official = score_official(EXPECTED, _invoice(total=372.50))
    assert official["total"] == {"correct": False, "within_band": True}
    assert not key_fields_correct(official)
    # M3 acepta la banda de 0.01.
    assert score_m3(EXPECTED, _invoice(total=372.50))["total"] is True
    assert score_official(EXPECTED, _invoice(total="372.49"))["total"]["correct"]


def test_missing_tax_counts_as_zero_only_when_reference_is_zero():
    zero = {**EXPECTED, "tax": 0.0}
    assert score_official(zero, _invoice(tax_total=None))["tax"]["correct"]
    assert not score_official(EXPECTED, _invoice(tax_total=None))["tax"]["correct"]


def test_unprinted_number_is_correct_only_when_left_empty():
    unprinted = {**EXPECTED, "invoice_number": None}
    assert score_official(unprinted, _invoice(invoice_number=None))["invoice_number"] == {
        "correct": True,
        "printed": False,
    }
    assert not score_official(unprinted, _invoice(invoice_number="X-1"))["invoice_number"][
        "correct"
    ]
    # M3 excluye el campo cuando la referencia no lo trae.
    assert score_m3(unprinted, _invoice(invoice_number="X-1"))["invoice_number"] is None


def test_date_uses_iso_prefix_and_currency_is_case_insensitive():
    official = score_official(EXPECTED, _invoice(issue_date="2024-03-12T00:00:00", currency="usd"))
    assert official["invoice_date"]["correct"]
    assert official["currency"]["correct"]
    assert not score_official(EXPECTED, _invoice(issue_date="12/03/2024"))["invoice_date"][
        "correct"
    ]


def test_only_scored_fields_are_returned():
    partial = {**EXPECTED, "scored": ["invoice_number", "total"]}
    assert set(score_official(partial, _invoice())) == {"invoice_number", "total"}


def test_empty_prediction_is_wrong_everywhere_printed():
    official = score_official(EXPECTED, {})
    assert not any(item["correct"] for item in official.values())
    assert not key_fields_correct(official)
    assert key_fields_correct({}) is False


def test_m3_matches_notebook_rules():
    m3 = score_m3(EXPECTED, _invoice(invoice_number="#No.ACM-100145", total="372,49"))
    assert m3 == {"invoice_number": True, "invoice_date": True, "total": True}
    assert score_m3({}, _invoice()) == {"invoice_number": None, "invoice_date": None, "total": None}
