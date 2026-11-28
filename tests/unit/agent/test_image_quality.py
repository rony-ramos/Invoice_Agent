"""Pruebas offline del detector de nitidez (sin OpenCV)."""

from __future__ import annotations

import builtins
import inspect
from typing import Any

import pytest
from PIL import Image, ImageDraw, ImageFilter

import invoice_agent.agent.image_quality as quality_module
from invoice_agent.agent.image_quality import (
    DEFAULT_BLUR_THRESHOLD,
    assess_image_quality,
    estimate_image_sharpness,
)


def _text_page(size: tuple[int, int] = (900, 600)) -> Image.Image:
    page = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(page)
    for row in range(12):
        y = 30 + row * 45
        draw.text(
            (40, y), f"Factura F001-{row:06d}  Total 1{row}7.50  Fecha 20/11/2026", fill="black"
        )
        draw.line((40, y + 30, 860, y + 30), fill="black", width=2)
    return page


def test_sharp_page_scores_well_above_the_threshold() -> None:
    page = _text_page()
    assert estimate_image_sharpness(page) > 10 * DEFAULT_BLUR_THRESHOLD
    assert assess_image_quality(page)["blurry"] is False


@pytest.mark.parametrize("radius", [2, 3, 5])
def test_blurred_page_is_flagged(radius: int) -> None:
    blurred = _text_page().filter(ImageFilter.GaussianBlur(radius))
    report = assess_image_quality(blurred)
    assert report["blurry"] is True
    assert report["sharpness"] < DEFAULT_BLUR_THRESHOLD
    assert report["threshold"] == DEFAULT_BLUR_THRESHOLD


def test_sharpness_decreases_monotonically_with_blur() -> None:
    page = _text_page()
    values = [
        estimate_image_sharpness(page.filter(ImageFilter.GaussianBlur(r))) for r in (0, 1, 2, 4)
    ]
    assert values == sorted(values, reverse=True)


def test_measure_is_resolution_independent_for_large_photos() -> None:
    page = _text_page()
    big = page.resize((page.width * 3, page.height * 3), Image.Resampling.NEAREST)
    assert estimate_image_sharpness(big) > 10 * DEFAULT_BLUR_THRESHOLD


def test_blank_and_tiny_images() -> None:
    assert estimate_image_sharpness(Image.new("RGB", (400, 300), "white")) == 0.0
    assert estimate_image_sharpness(Image.new("L", (2, 2))) == 0.0


def test_pillow_only_fallback_agrees_with_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    sharp_page = _text_page()
    blurred = sharp_page.filter(ImageFilter.GaussianBlur(3))
    real_import = builtins.__import__

    def no_numpy(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("numpy no disponible")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_numpy)
    assert assess_image_quality(sharp_page)["blurry"] is False
    assert assess_image_quality(blurred)["blurry"] is True


def test_does_not_use_opencv_and_validates_arguments() -> None:
    source = inspect.getsource(quality_module)
    assert "import cv2" not in source and "from cv2" not in source
    with pytest.raises(ValueError, match="max_side"):
        estimate_image_sharpness(_text_page(), max_side=8)
    with pytest.raises(ValueError, match="threshold"):
        assess_image_quality(_text_page(), threshold=float("nan"))


def test_does_not_mutate_the_input() -> None:
    page = _text_page()
    before = page.tobytes()
    estimate_image_sharpness(page)
    assert page.tobytes() == before and page.mode == "RGB"
