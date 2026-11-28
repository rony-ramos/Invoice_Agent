"""Detector ligero de nitidez (foto borrosa) sin OpenCV.

`estimate_image_sharpness` es la varianza de la Laplaciana 3x3 (4 vecinos) de la imagen en
escala de grises: los bordes nitidos del texto dan valores altos y una foto desenfocada,
valores cercanos a 0. Usa `numpy` si esta disponible y, si no, solo `Pillow`.

La imagen se reduce antes a `max_side` px de lado mayor para que la medida no dependa de la
resolucion de la camara. Con la factura ficticia de la demo la nitidez ronda 2000; con un
desenfoque gaussiano de radio 2 baja a ~20. El umbral por defecto (40) es conservador: solo
avisa ante desenfoques claros y nunca bloquea el procesamiento.
"""

from __future__ import annotations

import math
from typing import Any

DEFAULT_SHARPNESS_MAX_SIDE = 1000
DEFAULT_BLUR_THRESHOLD = 40.0
_LAPLACIAN_3X3 = (0, 1, 0, 1, -4, 1, 0, 1, 0)


def _prepare_gray(image: Any, max_side: int) -> Any:
    gray = image.convert("L")
    if max(gray.width, gray.height) > max_side:
        gray = gray.copy()
        gray.thumbnail((max_side, max_side))
    return gray


def _laplacian_variance_numpy(gray: Any) -> float:
    import numpy as np

    a = np.asarray(gray, dtype=np.float64)
    lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4.0 * a[1:-1, 1:-1]
    return float(lap.var())


def _laplacian_variance_pillow(gray: Any) -> float:
    """Variante solo-Pillow: kernel con offset 128 (los valores extremos se saturan)."""
    from PIL import ImageFilter, ImageStat

    kernel = ImageFilter.Kernel((3, 3), _LAPLACIAN_3X3, scale=1, offset=128)
    filtered = gray.filter(kernel).crop((1, 1, gray.width - 1, gray.height - 1))
    return float(ImageStat.Stat(filtered).var[0])


def estimate_image_sharpness(image: Any, *, max_side: int = DEFAULT_SHARPNESS_MAX_SIDE) -> float:
    """Varianza de la Laplaciana 3x3 en escala de grises (mayor = mas nitida). Funcion pura."""
    if isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < 16:
        raise ValueError("max_side debe ser un entero >= 16")
    gray = _prepare_gray(image, max_side)
    if gray.width < 3 or gray.height < 3:
        return 0.0
    try:
        value = _laplacian_variance_numpy(gray)
    except ImportError:
        value = _laplacian_variance_pillow(gray)
    return value if math.isfinite(value) else 0.0


def assess_image_quality(
    image: Any, *, threshold: float = DEFAULT_BLUR_THRESHOLD
) -> dict[str, Any]:
    """`{"sharpness", "threshold", "blurry"}` para registrar en la salida (sin bytes)."""
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold debe ser un numero finito >= 0")
    sharpness = estimate_image_sharpness(image)
    return {
        "sharpness": round(sharpness, 2),
        "threshold": float(threshold),
        "blurry": sharpness < threshold,
    }


__all__ = [
    "DEFAULT_BLUR_THRESHOLD",
    "DEFAULT_SHARPNESS_MAX_SIDE",
    "assess_image_quality",
    "estimate_image_sharpness",
]
