"""Validacion de imagenes con proteccion contra decompression bombs."""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass

from invoice_agent.ingestion.errors import DataValidationError

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".gif", ".webp"})
ALLOWED_FORMATS = frozenset({"JPEG", "PNG", "TIFF", "BMP", "GIF", "WEBP"})


@dataclass(frozen=True)
class ImageInfo:
    format: str
    width: int
    height: int
    mode: str


def is_image_name(name: str) -> bool:
    dot = name.rfind(".")
    return dot != -1 and name[dot:].lower() in IMAGE_EXTENSIONS


def validate_image(data: bytes, *, max_pixels: int) -> ImageInfo:
    """Valida formato e integridad sin decodificar la imagen completa.

    Rechaza imagenes con mas de `max_pixels` pixeles ANTES de decodificarlas y
    convierte las advertencias de decompression bomb de Pillow en errores.
    """
    from PIL import Image  # noqa: PLC0415 - dependencia del extra `ingestion`

    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            try:
                with Image.open(io.BytesIO(data)) as image:
                    width, height = image.size
                    if width * height > max_pixels:
                        raise DataValidationError("imagen con demasiados pixeles")
                    image_format = image.format or ""
                    mode = image.mode
                    image.verify()
            except DataValidationError:
                raise
            except (
                Image.DecompressionBombError,
                Image.DecompressionBombWarning,
                Image.UnidentifiedImageError,
                OSError,
                SyntaxError,
                ValueError,
            ) as exc:
                raise DataValidationError(f"imagen invalida: {type(exc).__name__}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit
    if image_format not in ALLOWED_FORMATS:
        raise DataValidationError("formato de imagen no permitido")
    return ImageInfo(image_format, width, height, mode)
