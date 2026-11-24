"""Idioma con evidencia, filtro de espanol, PII, duplicados y particiones reproducibles."""

from __future__ import annotations

import json

import pytest

from invoice_agent.ingestion.dedup import DuplicateIndex
from invoice_agent.ingestion.language import classify_text, filter_spanish
from invoice_agent.ingestion.pii import NOT_ASSESSED, scan_text
from invoice_agent.ingestion.splits import SPLITS, Record, assign_split, build_split_plan

ES = "El recibo de la tienda fue pagado por el cliente en la caja y no hay mas deuda pendiente"
EN = "The invoice from the store was paid by the customer and there is no other debt to settle"
FR = "Le client a paye la facture dans le magasin et il n'y a pas de dette pour la maison"


def test_language_classification_with_evidence() -> None:
    es, en, fr = classify_text(ES), classify_text(EN), classify_text(FR)
    assert (es.label, en.label, fr.label) == ("es", "en", "fr")
    data = es.as_dict()
    assert data["method"] == "stopword_profile_v1"
    assert data["status"] == "heuristic_unverified"  # nunca se presenta como certeza
    assert data["tokens"] > 10 and data["hits"]["es"] > 0


def test_language_is_undetermined_for_short_or_ambiguous_text() -> None:
    assert classify_text("Total 25.00").label == "undetermined"
    assert classify_text("").label == "undetermined"
    assert classify_text("xyz qwerty zzz plok trem blor nask").label == "undetermined"


def test_spanish_filter_decisions() -> None:
    samples = [
        ("s1", ES, None),
        ("s2", ES, "es"),
        ("s3", EN, "en"),
        ("s4", EN, None),
        ("s5", ES, "en"),  # conflicto entre heuristica e idioma declarado
        ("s6", "Total 25.00", None),
        ("s7", None, "es"),
        ("s8", "   ", None),
    ]
    decisions = {d.sample_id: d for d in filter_spanish(samples)}
    assert [decisions[s].decision for s in ("s1", "s2")] == ["include", "include"]
    assert [decisions[s].decision for s in ("s3", "s4")] == ["exclude", "exclude"]
    assert decisions["s5"].decision == "review" and decisions["s5"].reason == "conflicto"
    assert decisions["s6"].decision == "review"
    assert decisions["s7"].reason == "sin_texto" and decisions["s8"].reason == "sin_texto"
    assert decisions["s1"].evidence["method"] == "stopword_profile_v1"


def test_emails_and_urls_do_not_distort_language_detection() -> None:
    # "com" es una palabra funcional del portugues: un email no debe inclinar el resultado
    text = "Escribir a ana.perez@example.com para consultas del pago"
    assert classify_text(text).label != "pt"
    assert classify_text(text).tokens == classify_text("Escribir a para consultas del pago").tokens
    assert classify_text(ES + " https://example.com/x?a=1").label == "es"


def test_weak_evidence_is_sent_to_review_instead_of_excluded() -> None:
    weak = "xyz Escribir a para consultas del pago the"  # evidencia mixta y debil
    decision = filter_spanish([("w", weak, None)])[0]
    assert decision.decision in ("review", "include")  # nunca se excluye con evidencia debil
    # con idioma declarado no espanol y heuristica no espanola SI se excluye
    assert filter_spanish([("e", EN, "en")])[0].reason == "declarado_y_heuristica_no_es"


def test_pii_scan_counts_categories_without_keeping_text() -> None:
    text = (
        "Contacto ana.perez@example.com o +34 912 345 678. Tarjeta 4111 1111 1111 1111. "
        "IBAN GB82WEST12345698765432. Orden 1234567890123 invalida."
    )
    scan = scan_text(text)
    assert scan.counts["email"] == 1
    assert scan.counts["phone"] >= 1
    assert scan.counts["payment_card"] == 1  # el numero con Luhn invalido no cuenta
    assert scan.counts["iban"] == 1
    assert scan.status == "detected"
    serialized = json.dumps(scan.as_dict())
    for fragment in ("ana.perez", "4111", "GB82", "example.com"):
        assert fragment not in serialized


def test_pii_scan_clean_text_and_not_assessed_marker() -> None:
    scan = scan_text("Recibo de compra por 25 unidades")
    assert scan.status == "none_detected" and scan.total == 0
    assert NOT_ASSESSED["status"] == "not_assessed"


def test_pii_scan_merge_adds_counts() -> None:
    first, second = scan_text("a@b.co"), scan_text("c@d.co e@f.co")
    first.merge(second)
    assert first.counts["email"] == 3


def test_duplicate_index_reports_exact_duplicates_only() -> None:
    index = DuplicateIndex()
    assert index.check("aa", "raw/one") is None
    assert index.check("bb", "raw/two") is None
    assert index.check("aa", "raw/three") == "raw/one"
    assert index.check("aa", "raw/one") == "raw/one"  # misma ubicacion: no es duplicado
    assert index.duplicates == [{"sha256": "aa", "original": "raw/one", "duplicate": "raw/three"}]
    assert len(index) == 2


def _records(n: int = 300, writers: int = 20, *, with_writer: bool = True) -> list[Record]:
    return [
        Record(f"s{i:04d}", writer_id=f"w{i % writers}" if with_writer else None) for i in range(n)
    ]


def test_assign_split_is_deterministic_and_seed_dependent() -> None:
    ratios = (0.8, 0.1, 0.1)
    assert assign_split("k", "seed", ratios) == assign_split("k", "seed", ratios)
    values = {assign_split(f"k{i}", "A", ratios) for i in range(50)}
    assert values == set(SPLITS)
    differs = any(
        assign_split(f"k{i}", "A", ratios) != assign_split(f"k{i}", "B", ratios) for i in range(200)
    )
    assert differs
    with pytest.raises(ValueError):
        assign_split("k", "s", (0.5, 0.5, 0.5))


def test_split_plan_is_reproducible_regardless_of_input_order() -> None:
    records = _records()
    first = build_split_plan(records, seed="s", writer_ids_reliable=True)
    second = build_split_plan(list(reversed(records)), seed="s", writer_ids_reliable=True)
    assert first == second


def test_writer_grouped_split_has_no_writer_leakage() -> None:
    plan = build_split_plan(_records(), seed="s", writer_ids_reliable=True)
    assert plan["strategy"] == "writer_grouped"
    assert plan["leakage_risk"] == "none_detected"
    assert plan["writers_in_multiple_splits"] == []
    by_writer: dict[str, set[str]] = {}
    for record in _records():
        by_writer.setdefault(str(record.writer_id), set()).add(
            plan["assignments"][record.sample_id]
        )
    assert all(len(splits) == 1 for splits in by_writer.values())


def test_sample_level_split_marks_leakage_unknown() -> None:
    plan = build_split_plan(_records(with_writer=False), seed="s")
    assert plan["strategy"] == "sample_hash"
    assert plan["leakage_risk"] == "unknown"  # sin escritores fiables no se afirma ausencia de fuga


def test_official_splits_are_preserved() -> None:
    records = [Record("a", official_split="test"), Record("b", official_split="train"), Record("c")]
    plan = build_split_plan(records, seed="s")
    assert plan["strategy"] == "official"
    assert plan["assignments"]["a"] == "test" and plan["assignments"]["b"] == "train"
    assert plan["assignments"]["c"] in SPLITS
