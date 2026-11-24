"""Particiones reproducibles train/validation/test sin fuga de escritores."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Record:
    """Muestra normalizada (la produce un adaptador de anotaciones por dataset)."""

    sample_id: str
    writer_id: str | None = None
    text: str | None = None
    declared_language: str | None = None
    official_split: str | None = None
    writing_origin: str | None = None


def assign_split(group_key: str, seed: str, ratios: tuple[float, float, float]) -> str:
    """Asignacion determinista por hash: misma semilla y clave => misma particion."""
    if abs(sum(ratios) - 1.0) > 1e-9 or any(r < 0 for r in ratios):
        raise ValueError("las proporciones deben ser >= 0 y sumar 1")
    digest = hashlib.sha256(f"{seed}|{group_key}".encode()).digest()
    point = int.from_bytes(digest[:8], "big") / 2**64
    if point < ratios[0]:
        return SPLITS[0]
    if point < ratios[0] + ratios[1]:
        return SPLITS[1]
    return SPLITS[2]


def build_split_plan(
    records: Iterable[Record],
    *,
    seed: str,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    writer_ids_reliable: bool = False,
    keep_official_splits: bool = True,
) -> dict[str, object]:
    """Construye el plan de particiones.

    - Con `official_split` y `keep_official_splits`, se respeta la particion oficial.
    - Con IDs de escritor fiables, la unidad de asignacion es el escritor (todas sus
      muestras caen en la misma particion: sin fuga entre train y test).
    - Sin IDs fiables, se asigna por muestra y se marca `leakage_risk: unknown`.
    """
    assignments: dict[str, str] = {}
    writer_splits: dict[str, set[str]] = {}
    used_official = False
    for record in sorted(records, key=lambda r: r.sample_id):
        if keep_official_splits and record.official_split in SPLITS:
            split = record.official_split
            used_official = True
        else:
            use_writer = writer_ids_reliable and record.writer_id
            group = f"writer:{record.writer_id}" if use_writer else f"sample:{record.sample_id}"
            split = assign_split(group, seed, ratios)
        assignments[record.sample_id] = split
        if writer_ids_reliable and record.writer_id:
            writer_splits.setdefault(record.writer_id, set()).add(split)

    leaking = sorted(w for w, s in writer_splits.items() if len(s) > 1)
    if not writer_ids_reliable:
        leakage = "unknown"
    else:
        leakage = "detected" if leaking else "none_detected"
    if used_official:
        strategy = "official"
    elif writer_ids_reliable:
        strategy = "writer_grouped"
    else:
        strategy = "sample_hash"
    counts = {name: sum(1 for s in assignments.values() if s == name) for name in SPLITS}
    return {
        "seed": seed,
        "ratios": list(ratios),
        "strategy": strategy,
        "writer_ids_reliable": writer_ids_reliable,
        "leakage_risk": leakage,
        "writers_in_multiple_splits": leaking,
        "counts": counts,
        "assignments": assignments,
    }
