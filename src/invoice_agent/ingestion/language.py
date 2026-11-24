"""Clasificacion heuristica de idioma CON evidencia y filtro de espanol.

IMPORTANTE: es una heuristica de perfiles de palabras funcionales (sin modelos
ni dependencias). Sirve para priorizar y detectar conflictos, NO para certificar
el idioma de un dataset: el idioma declarado en el catalogo sigue siendo
`pending_verification` hasta que una persona lo confirme con la fuente.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field

METHOD = "stopword_profile_v1"
MIN_TOKENS = 6
MIN_SCORE = 0.12
MIN_MARGIN = 0.04
# Excluir una muestra (decision mas costosa que revisarla) exige evidencia fuerte cuando
# el idioma declarado no la respalda.
EXCLUDE_MIN_SCORE = 0.25
EXCLUDE_MIN_MARGIN = 0.12

_STOPWORDS: dict[str, frozenset[str]] = {
    "es": frozenset(
        "el la los las un una unos unas de del y o en que es por con para su sus al lo "
        "como mas pero se no si sobre entre este esta ese esa muy tambien fue son ser "
        "hay donde cuando porque".split()
    ),
    "en": frozenset(
        "the and of to in is that it for with as was on are by this be or from at an "
        "have not but they his her which you were has had their will".split()
    ),
    "fr": frozenset(
        "le la les des du de un une et est en que qui dans pour pas sur au aux avec ce "
        "cette ces sont par plus ne se il elle nous vous ont".split()
    ),
    "pt": frozenset(
        "o a os as um uma de do da dos das e em que para com nao por mais se como mas "
        "foi ao ele ela sao seu sua ser tem".split()
    ),
    "it": frozenset(
        "il lo la i gli le un una di del della dei delle e che in per con non su come "
        "piu ma si sono questo questa anche ha".split()
    ),
    "de": frozenset(
        "der die das den dem des und ist in zu mit von nicht ein eine auf fur auch sich "
        "wie aber nach bei wird sind oder".split()
    ),
    "la": frozenset(
        "et in est non cum ad ut quod sed qui quae quam de ex per pro sunt esse ab "
        "eius nec aut si".split()
    ),
}
_CUES: dict[str, str] = {"es": "ñ¿¡", "pt": "ãõ", "de": "ßäöü", "fr": "çœ"}
_TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)
_NOISE = re.compile(r"\S+@\S+|(?:https?://|www\.)\S+", re.IGNORECASE)


@dataclass(frozen=True)
class LanguageEvidence:
    label: str  # codigo ISO 639-1 o "undetermined"
    score: float
    margin: float
    tokens: int
    hits: dict[str, int] = field(default_factory=dict)
    cue_chars: int = 0
    method: str = METHOD

    def as_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "score": round(self.score, 4),
            "margin": round(self.margin, 4),
            "tokens": self.tokens,
            "hits": dict(sorted(self.hits.items())),
            "cue_chars": self.cue_chars,
            "method": self.method,
            "status": "heuristic_unverified",
        }


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def classify_text(text: str) -> LanguageEvidence:
    # Emails y URLs aportan tokens espurios (p. ej. "com" es una palabra funcional del portugues).
    cleaned = _NOISE.sub(" ", text)
    tokens = _TOKEN.findall(_strip_accents(cleaned.casefold()))
    if len(tokens) < MIN_TOKENS:
        return LanguageEvidence("undetermined", 0.0, 0.0, len(tokens))
    hits = {lang: sum(1 for t in tokens if t in words) for lang, words in _STOPWORDS.items()}
    scores = {lang: count / len(tokens) for lang, count in hits.items()}
    cue_total = 0
    folded = cleaned.casefold()
    for lang, chars in _CUES.items():
        count = sum(folded.count(ch) for ch in chars)
        cue_total += count
        scores[lang] += min(count, 3) * 0.04
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    (best, best_score), (_, second_score) = ranked[0], ranked[1]
    margin = best_score - second_score
    if best_score < MIN_SCORE or margin < MIN_MARGIN:
        return LanguageEvidence("undetermined", best_score, margin, len(tokens), hits, cue_total)
    return LanguageEvidence(best, best_score, margin, len(tokens), hits, cue_total)


@dataclass(frozen=True)
class SpanishDecision:
    sample_id: str
    decision: str  # "include" | "exclude" | "review"
    reason: str
    evidence: dict[str, object]
    declared_language: str | None


_SPANISH_NAMES = {"es", "spa", "spanish", "espanol", "español", "castellano"}


def _declared_is_spanish(declared: str) -> bool:
    return declared.strip().lower() in _SPANISH_NAMES or declared.strip().lower().startswith("es-")


def filter_spanish(
    samples: Iterable[tuple[str, str | None, str | None]],
) -> list[SpanishDecision]:
    """Decide por muestra (sample_id, texto, idioma declarado) si es candidata a espanol.

    - include: la heuristica da `es` y el idioma declarado (si existe) tambien.
    - exclude: la heuristica da otro idioma y el idioma declarado tambien lo es; sin idioma
      declarado, solo con evidencia fuerte (EXCLUDE_MIN_SCORE / EXCLUDE_MIN_MARGIN).
    - review: sin texto, indeterminado, evidencia insuficiente o conflicto entre heuristica
      y declarado.
    No borra nada: produce un indice derivado; los originales no se tocan.
    """
    decisions: list[SpanishDecision] = []
    for sample_id, text, declared in samples:
        if not text or not text.strip():
            decisions.append(SpanishDecision(sample_id, "review", "sin_texto", {}, declared))
            continue
        evidence = classify_text(text)
        data = evidence.as_dict()
        declared_es = _declared_is_spanish(declared) if declared else None
        if evidence.label == "es" and declared_es in (True, None):
            decisions.append(SpanishDecision(sample_id, "include", "heuristica_es", data, declared))
        elif evidence.label not in ("es", "undetermined") and declared_es is False:
            decisions.append(
                SpanishDecision(
                    sample_id, "exclude", "declarado_y_heuristica_no_es", data, declared
                )
            )
        elif evidence.label not in ("es", "undetermined") and declared_es is None:
            if evidence.score >= EXCLUDE_MIN_SCORE and evidence.margin >= EXCLUDE_MIN_MARGIN:
                decisions.append(
                    SpanishDecision(sample_id, "exclude", "heuristica_no_es", data, declared)
                )
            else:
                decisions.append(
                    SpanishDecision(sample_id, "review", "evidencia_insuficiente", data, declared)
                )
        else:
            reason = "indeterminado" if evidence.label == "undetermined" else "conflicto"
            decisions.append(SpanishDecision(sample_id, "review", reason, data, declared))
    return decisions
