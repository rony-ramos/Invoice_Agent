"""Pruebas unitarias para metricas OCR/HTR en Python puro (`evaluation.metrics`)."""

from __future__ import annotations

import pytest

from invoice_agent.evaluation.metrics import (
    cer,
    evaluate_corpus,
    levenshtein_distance,
    normalize_text,
    paired_bootstrap_diff,
    wer,
)


def test_levenshtein_kitten_sitting_and_sequences() -> None:
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance("sitting", "kitten") == 3
    assert levenshtein_distance("", "") == 0
    assert levenshtein_distance("abc", "") == 3
    assert levenshtein_distance("", "abcd") == 4
    assert levenshtein_distance(["total", "neto"], ["total", "bruto"]) == 1


def test_normalize_text_preserves_spanish_characters_and_nfc() -> None:
    decomposed = "Facturacio\u0301n   Espan\u0303a\n\t¿Total?   ¡Correcto!"
    normalized = normalize_text(decomposed)
    assert normalized == "Facturación España ¿Total? ¡Correcto!"
    assert "ñ" in normalized and "¿" in normalized and "¡" in normalized


def test_cer_and_wer_edge_cases_and_exact_values() -> None:
    assert cer("", "") == 0.0
    assert cer("", "texto") == 1.0
    assert cer("texto", "") == 1.0
    assert wer("", "") == 0.0
    assert wer("   ", "") == 0.0
    assert wer("", "palabra") == 1.0
    assert wer("una palabra", "") == 1.0

    # NFD vs NFC equivalentes deben dar error cero
    assert cer("cafe\u0301", "café") == 0.0
    assert wer("¿Co\u0301mo   esta\u0301?", "¿Cómo está?") == 0.0

    # 1 sustitucion sobre 4 caracteres -> 0.25
    assert cer("1234", "1235") == pytest.approx(0.25)
    # 1 sustitucion sobre 2 palabras -> 0.5
    assert wer("factura pagada", "factura anulada") == pytest.approx(0.5)


def test_evaluate_corpus_is_deterministic_with_seed() -> None:
    refs = [
        "Factura N° 001-2026",
        "Total: S/ 118.00",
        "Cliente: José Ñañez",
        "¿Pago recibido? ¡Sí!",
    ]
    hyps = [
        "Factura N° 001-2026",
        "Total: S/ 118.50",
        "Cliente: Jose Ñañez",
        "¿Pago recibido? ¡Si!",
    ]
    first = evaluate_corpus(refs, hyps, n_bootstrap=300, seed=42)
    second = evaluate_corpus(refs, hyps, n_bootstrap=300, seed=42)
    assert first == second
    assert first["n"] == 4
    assert first["cer_ci95"][0] <= first["cer"] <= first["cer_ci95"][1]
    assert first["wer_ci95"][0] <= first["wer"] <= first["wer_ci95"][1]


def test_paired_bootstrap_diff_detects_significant_improvement() -> None:
    refs = [f"Factura número {i:02d} total español" for i in range(20)]
    hyps_bad = [f"Faktura nunero {i:02d} totl espnol" for i in range(20)]
    hyps_good = [f"Factura número {i:02d} total español" for i in range(20)]

    diff_a = paired_bootstrap_diff(refs, hyps_bad, hyps_good, n_bootstrap=500, seed=42)
    diff_b = paired_bootstrap_diff(refs, hyps_bad, hyps_good, n_bootstrap=500, seed=42)
    assert diff_a == diff_b
    assert diff_a["n"] == 20
    assert diff_a["cer_diff"] < 0.0
    assert diff_a["wer_diff"] < 0.0
    assert diff_a["cer_diff_ci95"][1] < 0.0
    assert diff_a["wer_diff_ci95"][1] < 0.0
    assert diff_a["significant_cer_improvement"] is True

    same = paired_bootstrap_diff(refs, hyps_good, hyps_good, n_bootstrap=200, seed=42)
    assert same["cer_diff"] == 0.0
    assert same["cer_diff_ci95"] == [0.0, 0.0]
    assert same["significant_cer_improvement"] is False


def test_corpus_validation_errors() -> None:
    with pytest.raises(ValueError):
        evaluate_corpus([], [])
    with pytest.raises(ValueError):
        evaluate_corpus(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        paired_bootstrap_diff(["a"], ["a"], ["a"], n_bootstrap=0)
