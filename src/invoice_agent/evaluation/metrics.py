"""Metricas de evaluacion OCR/HTR en Python puro (CER, WER y bootstrap pareado)."""

from __future__ import annotations

import random
import re
import unicodedata
from collections.abc import Iterable, Sequence
from typing import Any

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normaliza a Unicode NFC conservando tildes, n con virgulilla, ¿ y ¡.

    Colapsa espacios redundantes (incluidos saltos de linea y tabulaciones) a un
    unico espacio ASCII y elimina espacios iniciales/finales.
    """
    nfc = unicodedata.normalize("NFC", text)
    return _WHITESPACE_RE.sub(" ", nfc).strip()


def levenshtein_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Distancia de Levenshtein con complejidad espacial O(min(m, n))."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)

    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        current = [i]
        for j, item_b in enumerate(b, start=1):
            insert_cost = current[j - 1] + 1
            delete_cost = previous[j] + 1
            replace_cost = previous[j - 1] + (0 if item_a == item_b else 1)
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]


def _char_stats(ref: str, hyp: str) -> tuple[int, int]:
    ref_norm = normalize_text(ref)
    hyp_norm = normalize_text(hyp)
    return levenshtein_distance(ref_norm, hyp_norm), len(ref_norm)


def _word_stats(ref: str, hyp: str) -> tuple[int, int]:
    ref_words = normalize_text(ref).split()
    hyp_words = normalize_text(hyp).split()
    return levenshtein_distance(ref_words, hyp_words), len(ref_words)


def _safe_rate(edits: int, ref_length: int) -> float:
    if ref_length == 0:
        return 0.0 if edits == 0 else 1.0
    return edits / ref_length


def cer(ref: str, hyp: str) -> float:
    """Character Error Rate (CER) sobre texto normalizado en NFC."""
    edits, ref_length = _char_stats(ref, hyp)
    return _safe_rate(edits, ref_length)


def wer(ref: str, hyp: str) -> float:
    """Word Error Rate (WER) sobre palabras de texto normalizado en NFC."""
    edits, ref_length = _word_stats(ref, hyp)
    return _safe_rate(edits, ref_length)


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = quantile * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def _validate_bootstrap_args(n_bootstrap: int, refs_list: list[str], *others: list[str]) -> int:
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap debe ser >= 1")
    n = len(refs_list)
    if n == 0:
        raise ValueError("refs no puede estar vacio")
    for seq in others:
        if len(seq) != n:
            raise ValueError("todas las secuencias deben tener la misma longitud")
    return n


def evaluate_corpus(
    refs: Iterable[str],
    hyps: Iterable[str],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evalua CER y WER micro-promediados con intervalos de confianza bootstrap 95%."""
    refs_list = list(refs)
    hyps_list = list(hyps)
    n = _validate_bootstrap_args(n_bootstrap, refs_list, hyps_list)

    char_stats = [_char_stats(r, h) for r, h in zip(refs_list, hyps_list, strict=True)]
    word_stats = [_word_stats(r, h) for r, h in zip(refs_list, hyps_list, strict=True)]

    point_cer = _safe_rate(sum(e for e, _ in char_stats), sum(ln for _, ln in char_stats))
    point_wer = _safe_rate(sum(e for e, _ in word_stats), sum(ln for _, ln in word_stats))

    # noqa: S311 - muestreo bootstrap deterministico para estadistica de evaluacion
    rng = random.Random(seed)  # noqa: S311
    cer_samples: list[float] = []
    wer_samples: list[float] = []
    for _ in range(n_bootstrap):
        c_edits = 0
        c_len = 0
        w_edits = 0
        w_len = 0
        for _ in range(n):
            idx = rng.randrange(n)
            ce, cl = char_stats[idx]
            we, wl = word_stats[idx]
            c_edits += ce
            c_len += cl
            w_edits += we
            w_len += wl
        cer_samples.append(_safe_rate(c_edits, c_len))
        wer_samples.append(_safe_rate(w_edits, w_len))

    cer_samples.sort()
    wer_samples.sort()
    return {
        "n": n,
        "cer": point_cer,
        "cer_ci95": [_percentile(cer_samples, 0.025), _percentile(cer_samples, 0.975)],
        "wer": point_wer,
        "wer_ci95": [_percentile(wer_samples, 0.025), _percentile(wer_samples, 0.975)],
    }


def paired_bootstrap_diff(
    refs: Iterable[str],
    hyps_a: Iterable[str],
    hyps_b: Iterable[str],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Calcula la diferencia pareada (b - a) en CER y WER con IC 95% bootstrap.

    Un valor negativo en `cer_diff` indica que `hyps_b` reduce el error respecto a `hyps_a`.
    """
    refs_list = list(refs)
    a_list = list(hyps_a)
    b_list = list(hyps_b)
    n = _validate_bootstrap_args(n_bootstrap, refs_list, a_list, b_list)

    char_a = [_char_stats(r, h) for r, h in zip(refs_list, a_list, strict=True)]
    char_b = [_char_stats(r, h) for r, h in zip(refs_list, b_list, strict=True)]
    word_a = [_word_stats(r, h) for r, h in zip(refs_list, a_list, strict=True)]
    word_b = [_word_stats(r, h) for r, h in zip(refs_list, b_list, strict=True)]

    cer_a = _safe_rate(sum(e for e, _ in char_a), sum(ln for _, ln in char_a))
    cer_b = _safe_rate(sum(e for e, _ in char_b), sum(ln for _, ln in char_b))
    wer_a = _safe_rate(sum(e for e, _ in word_a), sum(ln for _, ln in word_a))
    wer_b = _safe_rate(sum(e for e, _ in word_b), sum(ln for _, ln in word_b))

    rng = random.Random(seed)  # noqa: S311
    cer_diffs: list[float] = []
    wer_diffs: list[float] = []
    for _ in range(n_bootstrap):
        ca_e = ca_l = cb_e = cb_l = 0
        wa_e = wa_l = wb_e = wb_l = 0
        for _ in range(n):
            idx = rng.randrange(n)
            ae, al = char_a[idx]
            be, bl = char_b[idx]
            ca_e += ae
            ca_l += al
            cb_e += be
            cb_l += bl

            wae, wal = word_a[idx]
            wbe, wbl = word_b[idx]
            wa_e += wae
            wa_l += wal
            wb_e += wbe
            wb_l += wbl

        cer_diffs.append(_safe_rate(cb_e, cb_l) - _safe_rate(ca_e, ca_l))
        wer_diffs.append(_safe_rate(wb_e, wb_l) - _safe_rate(wa_e, wa_l))

    cer_diffs.sort()
    wer_diffs.sort()
    cer_ci95 = [_percentile(cer_diffs, 0.025), _percentile(cer_diffs, 0.975)]
    wer_ci95 = [_percentile(wer_diffs, 0.025), _percentile(wer_diffs, 0.975)]
    return {
        "n": n,
        "cer_diff": cer_b - cer_a,
        "cer_diff_ci95": cer_ci95,
        "wer_diff": wer_b - wer_a,
        "wer_diff_ci95": wer_ci95,
        "significant_cer_improvement": cer_ci95[1] < 0.0,
    }
