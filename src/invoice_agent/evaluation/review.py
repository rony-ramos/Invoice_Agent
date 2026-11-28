"""Metricas de la decision de revision humana (`needs_review`).

La exactitud por campo no basta: un sistema que acierta el 90 % pero deja pasar sin revision
el 10 % restante es peor, en operacion, que uno que acierta lo mismo y marca sus errores.

Cada registro describe un documento:

    {"needs_review": bool, "correct": bool}

donde `correct` es True si todos los campos clave evaluados coinciden con la referencia.

- `auto_accept_rate`: fraccion de documentos que NO pasan a revision (cobertura).
- `auto_accept_precision`: de los autoaceptados, fraccion correcta. Es la cifra a maximizar.
- `silent_errors`: autoaceptados con algun campo erroneo (errores que nadie revisara).
- `error_catch_rate`: de los documentos con error, fraccion marcada para revision.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


def review_metrics(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Calcula cobertura, precision de autoaceptacion y errores silenciosos."""
    rows = list(records)
    for index, row in enumerate(rows):
        for key in ("needs_review", "correct"):
            if not isinstance(row.get(key), bool):
                raise ValueError(f"registro {index}: `{key}` debe ser bool")

    n = len(rows)
    accepted = [r for r in rows if not r["needs_review"]]
    wrong = [r for r in rows if not r["correct"]]
    silent = [r for r in accepted if not r["correct"]]
    caught = [r for r in wrong if r["needs_review"]]
    return {
        "n": n,
        "auto_accepted": len(accepted),
        "auto_accept_rate": len(accepted) / n if n else 0.0,
        "auto_accept_precision": (
            sum(r["correct"] for r in accepted) / len(accepted) if accepted else None
        ),
        "silent_errors": len(silent),
        "documents_with_errors": len(wrong),
        "error_catch_rate": len(caught) / len(wrong) if wrong else None,
    }


__all__ = ["review_metrics"]
