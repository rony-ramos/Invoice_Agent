"""Adaptadores de motores OCR/HTR y carga segura de imagenes y PDFs.

Todos los motores pesados (Pillow, NumPy, RapidOCR, PaddleOCR, EasyOCR, PyTorch,
Transformers, pypdfium2) se importan de forma perezosa para permitir ejecucion y
pruebas offline en entornos ligeros.
"""

from __future__ import annotations

import io
import math
import os
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

DEFAULT_MAX_IMAGE_PIXELS = 100_000_000


@dataclass(frozen=True)
class Recognition:
    """Resultado de reconocimiento de una linea o recorte de texto."""

    text: str
    confidence: float
    engine: str
    latency_ms: float


@dataclass(frozen=True)
class TextRegion:
    """Region de texto detectada y reconocida sobre una imagen."""

    region_id: str
    bbox: tuple[float, float, float, float]
    text: str
    confidence: float
    engine: str

    def to_dict(self) -> dict[str, Any]:
        """Serializa la region sin datos binarios de imagen."""
        return {
            "region_id": self.region_id,
            "bbox": [float(coord) for coord in self.bbox],
            "text": self.text,
            "confidence": float(self.confidence),
            "engine": self.engine,
        }


@runtime_checkable
class OCREngine(Protocol):
    """Interfaz comun para motores de reconocimiento OCR y HTR."""

    def recognize(self, image: Any) -> Recognition:
        """Reconoce el texto completo de una imagen o recorte."""
        ...

    def detect_and_recognize(self, image: Any) -> list[TextRegion]:
        """Detecta regiones y reconoce el texto de cada una."""
        ...


TextRecognitionEngine = OCREngine


def _validate_pixel_limit(width: int, height: int, max_pixels: int) -> None:
    if width <= 0 or height <= 0:
        raise ValueError("las dimensiones de la imagen deben ser positivas")
    if width * height > max_pixels:
        raise ValueError(
            f"la imagen ({width}x{height} = {width * height} px) supera max_pixels={max_pixels}"
        )


def _render_pdf_first_page(pdf_source: bytes | Path, *, max_pixels: int) -> Any:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise RuntimeError(
            "pypdfium2 es requerido para renderizar documentos PDF (extra `agent`)"
        ) from exc

    doc = pdfium.PdfDocument(pdf_source)
    page = None
    bitmap = None
    try:
        if len(doc) == 0:
            raise ValueError("el PDF no contiene paginas")
        page = doc[0]
        width_pt, height_pt = page.get_size()
        scale = 2.0
        if width_pt > 0 and height_pt > 0:
            if (width_pt * scale) * (height_pt * scale) > max_pixels:
                scale = 1.0
            if (width_pt * scale) * (height_pt * scale) > max_pixels:
                raise ValueError("la pagina PDF supera max_pixels incluso a escala 1x")
        bitmap = page.render(scale=scale)
        pil_image = bitmap.to_pil()
        _validate_pixel_limit(pil_image.width, pil_image.height, max_pixels)
        return pil_image.convert("RGB")
    finally:
        if bitmap is not None and hasattr(bitmap, "close"):
            bitmap.close()
        if page is not None and hasattr(page, "close"):
            page.close()
        if hasattr(doc, "close"):
            doc.close()


def _open_pillow_stream(stream: io.BytesIO | Path, *, max_pixels: int) -> Any:
    from PIL import Image

    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            try:
                with Image.open(stream) as img:
                    _validate_pixel_limit(img.width, img.height, max_pixels)
                    img.load()
                    return img.convert("RGB")
            except ValueError:
                raise
            except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
                raise ValueError(
                    f"imagen supera max_pixels={max_pixels}: {type(exc).__name__}"
                ) from exc
            except (
                Image.UnidentifiedImageError,
                OSError,
                SyntaxError,
            ) as exc:
                raise ValueError(f"imagen invalida o insegura: {type(exc).__name__}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit


def load_document_image(source: Any, *, max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS) -> Any:
    """Carga JPEG/PNG/etc. o pagina 1 de un PDF como `PIL.Image.Image` RGB.

    Aplica proteccion contra decompression bombs respetando `max_pixels`.
    """
    from PIL import Image

    if max_pixels <= 0:
        raise ValueError("max_pixels debe ser mayor que cero")

    if isinstance(source, Image.Image):
        _validate_pixel_limit(source.width, source.height, max_pixels)
        return source.convert("RGB")

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"no existe el archivo de documento: {path}")
        if path.suffix.lower() == ".pdf":
            return _render_pdf_first_page(path, max_pixels=max_pixels)
        with path.open("rb") as handle:
            head = handle.read(5)
        if head == b"%PDF-":
            return _render_pdf_first_page(path, max_pixels=max_pixels)
        return _open_pillow_stream(path, max_pixels=max_pixels)

    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        if raw[:5] == b"%PDF-":
            return _render_pdf_first_page(raw, max_pixels=max_pixels)
        return _open_pillow_stream(io.BytesIO(raw), max_pixels=max_pixels)

    if hasattr(source, "read") and callable(source.read):
        raw = source.read()
        if not isinstance(raw, (bytes, bytearray)):
            raise TypeError("el flujo de entrada debe devolver bytes")
        return load_document_image(bytes(raw), max_pixels=max_pixels)

    raise TypeError(
        f"tipo de fuente no soportado para load_document_image: {type(source).__name__}"
    )


def _quad_to_bbox(points: Any) -> tuple[float, float, float, float]:
    if (
        isinstance(points, (list, tuple))
        and len(points) == 4
        and all(isinstance(v, (int, float)) for v in points)
    ):
        x1, y1, x2, y2 = (float(v) for v in points)
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    coords = list(points)
    xs = [float(pt[0]) for pt in coords]
    ys = [float(pt[1]) for pt in coords]
    return (min(xs), min(ys), max(xs), max(ys))


def _clamp_confidence(value: Any) -> float:
    try:
        conf = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(conf):
        return 0.0
    return max(0.0, min(1.0, conf))


class EasyOCREngine:
    """Adaptador perezoso para EasyOCR como respaldo explicito."""

    def __init__(self, langs: Sequence[str] = ("es", "en"), *, gpu: bool = False) -> None:
        self.langs = tuple(langs)
        self.gpu = gpu
        self._reader: Any = None

    def _ensure_loaded(self) -> Any:
        if self._reader is None:
            try:
                import easyocr
            except ImportError as exc:
                raise RuntimeError("easyocr no esta instalado en este entorno") from exc
            self._reader = easyocr.Reader(list(self.langs), gpu=self.gpu)
        return self._reader

    def detect_and_recognize(self, image: Any) -> list[TextRegion]:
        """Detecta y lee regiones con EasyOCR."""
        import numpy as np

        rgb = load_document_image(image)
        reader = self._ensure_loaded()
        raw_results = reader.readtext(np.asarray(rgb))
        regions: list[TextRegion] = []
        for idx, item in enumerate(raw_results or []):
            box, text, conf = item[0], item[1], item[2]
            regions.append(
                TextRegion(
                    region_id=f"r{idx:03d}",
                    bbox=_quad_to_bbox(box),
                    text=str(text).strip(),
                    confidence=_clamp_confidence(conf),
                    engine="easyocr",
                )
            )
        return regions

    def recognize(self, image: Any) -> Recognition:
        """Reconoce el texto completo de la imagen promediando confianza de regiones."""
        start = time.perf_counter()
        regions = self.detect_and_recognize(image)
        latency_ms = (time.perf_counter() - start) * 1000.0
        text = " ".join(r.text for r in regions if r.text).strip()
        confidence = sum(r.confidence for r in regions) / len(regions) if regions else 0.0
        return Recognition(
            text=text,
            confidence=confidence,
            engine="easyocr",
            latency_ms=latency_ms,
        )


class PaddleEngine:
    """Adaptador OCR unificado: prioriza RapidOCR ONNX, luego PaddleOCR y EasyOCR."""

    _VALID_BACKENDS = frozenset({"auto", "rapidocr", "paddleocr", "easyocr"})

    def __init__(self, backend: str = "auto", lang: str = "es") -> None:
        if backend not in self._VALID_BACKENDS:
            raise ValueError(
                f"backend invalido {backend!r}; permitidos: {sorted(self._VALID_BACKENDS)}"
            )
        self.backend = backend
        self.lang = lang
        self._engine: Any = None
        self._active_backend: str | None = None

    def _init_rapidocr(self) -> Any:
        from rapidocr_onnxruntime import RapidOCR

        self._active_backend = "rapidocr"
        return RapidOCR()

    def _init_paddleocr(self) -> Any:
        from paddleocr import PaddleOCR

        self._active_backend = "paddleocr"
        try:
            return PaddleOCR(lang=self.lang, use_angle_cls=True, show_log=False)
        except TypeError:
            return PaddleOCR(lang=self.lang)

    def _init_easyocr(self) -> Any:
        langs = (self.lang,) if self.lang == "en" else (self.lang, "en")
        self._active_backend = "easyocr"
        return EasyOCREngine(langs=langs)

    def _ensure_loaded(self) -> tuple[str, Any]:
        if self._engine is not None and self._active_backend is not None:
            return self._active_backend, self._engine

        if self.backend == "rapidocr":
            try:
                self._engine = self._init_rapidocr()
            except ImportError as exc:
                raise RuntimeError("rapidocr-onnxruntime no esta instalado") from exc
        elif self.backend == "paddleocr":
            try:
                self._engine = self._init_paddleocr()
            except ImportError as exc:
                raise RuntimeError("paddleocr no esta instalado") from exc
        elif self.backend == "easyocr":
            self._engine = self._init_easyocr()
        else:
            try:
                self._engine = self._init_rapidocr()
            except ImportError:
                try:
                    self._engine = self._init_paddleocr()
                except ImportError as exc:
                    raise RuntimeError(
                        "ningun backend PP-OCR disponible: instala rapidocr-onnxruntime o paddleocr"
                    ) from exc

        assert self._active_backend is not None  # noqa: S101
        return self._active_backend, self._engine

    def _parse_paddle_output(self, raw: Any) -> list[TextRegion]:
        regions: list[TextRegion] = []
        if not raw:
            return regions

        # Soporte para PaddleOCR 2.x: [[[box, (text, score)], ...]]
        if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], list):
            items = raw[0]
        else:
            items = raw
        for item in items or []:
            if isinstance(item, dict):
                texts = item.get("rec_texts", [])
                scores = item.get("rec_scores", [])
                polys = item.get("rec_polys", []) or item.get("dt_polys", [])
                for text, score, poly in zip(texts, scores, polys, strict=False):
                    idx = len(regions)
                    regions.append(
                        TextRegion(
                            region_id=f"r{idx:03d}",
                            bbox=_quad_to_bbox(poly),
                            text=str(text).strip(),
                            confidence=_clamp_confidence(score),
                            engine="paddleocr",
                        )
                    )
                continue

            if isinstance(item, (list, tuple)) and len(item) >= 2:
                box, rec = item[0], item[1]
                if isinstance(rec, (list, tuple)) and len(rec) >= 2:
                    text, score = rec[0], rec[1]
                    idx = len(regions)
                    regions.append(
                        TextRegion(
                            region_id=f"r{idx:03d}",
                            bbox=_quad_to_bbox(box),
                            text=str(text).strip(),
                            confidence=_clamp_confidence(score),
                            engine="paddleocr",
                        )
                    )
        return regions

    def detect_and_recognize(self, image: Any) -> list[TextRegion]:
        """Detecta y reconoce regiones de texto usando el backend configurado."""
        active_backend, engine = self._ensure_loaded()
        if active_backend == "easyocr":
            return engine.detect_and_recognize(image)

        import numpy as np

        rgb = load_document_image(image)
        arr = np.asarray(rgb)

        if active_backend == "rapidocr":
            raw_result, _ = engine(arr)
            regions: list[TextRegion] = []
            for idx, item in enumerate(raw_result or []):
                box, text, score = item[0], item[1], item[2]
                regions.append(
                    TextRegion(
                        region_id=f"r{idx:03d}",
                        bbox=_quad_to_bbox(box),
                        text=str(text).strip(),
                        confidence=_clamp_confidence(score),
                        engine="rapidocr",
                    )
                )
            return regions

        try:
            raw_paddle = engine.ocr(arr, cls=True)
        except TypeError:
            raw_paddle = engine.ocr(arr)
        return self._parse_paddle_output(raw_paddle)

    def recognize(self, image: Any) -> Recognition:
        """Reconoce el texto completo de la imagen."""
        start = time.perf_counter()
        regions = self.detect_and_recognize(image)
        latency_ms = (time.perf_counter() - start) * 1000.0
        engine_name = self._active_backend or self.backend
        text = " ".join(r.text for r in regions if r.text).strip()
        confidence = sum(r.confidence for r in regions) / len(regions) if regions else 0.0
        return Recognition(
            text=text,
            confidence=confidence,
            engine=engine_name,
            latency_ms=latency_ms,
        )


class TrOCREngine:
    """Adaptador perezoso de TrOCR (Hugging Face) con `trust_remote_code=False` fijo."""

    trust_remote_code: bool = False

    def __init__(
        self,
        model_id: str,
        revision: str | None = None,
        device: str | None = None,
        *,
        num_beams: int = 4,
        max_new_tokens: int = 128,
    ) -> None:
        if not model_id or not isinstance(model_id, str):
            raise ValueError("model_id debe ser una cadena no vacia")
        for name, value in (("num_beams", num_beams), ("max_new_tokens", max_new_tokens)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} debe ser un entero >= 1")
        self.model_id = model_id
        self.revision = revision
        self.device = device
        # Decodificacion explicita: sin max_new_tokens, generate() corta en 20 tokens por defecto.
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self._processor: Any = None
        self._model: Any = None
        self._resolved_device: str | None = None

    def __repr__(self) -> str:
        return (
            f"TrOCREngine(model_id={self.model_id!r}, "
            f"revision={self.revision!r}, device={self.device!r}, "
            f"num_beams={self.num_beams!r}, max_new_tokens={self.max_new_tokens!r})"
        )

    def _ensure_loaded(self) -> tuple[Any, Any, str]:
        if self._processor is not None and self._model is not None and self._resolved_device:
            return self._processor, self._model, self._resolved_device

        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        except ImportError as exc:
            raise RuntimeError(
                "torch y transformers son requeridos para TrOCREngine (extra `ml`)"
            ) from exc

        kwargs: dict[str, Any] = {"trust_remote_code": False}
        if self.revision:
            kwargs["revision"] = self.revision
        hf_token = os.environ.get("HF_TOKEN", "").strip()
        if hf_token:
            kwargs["token"] = hf_token

        processor = TrOCRProcessor.from_pretrained(self.model_id, **kwargs)
        model = VisionEncoderDecoderModel.from_pretrained(self.model_id, **kwargs)
        resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model.to(resolved_device)
        model.eval()

        self._processor = processor
        self._model = model
        self._resolved_device = resolved_device
        return processor, model, resolved_device

    def recognize(self, image: Any) -> Recognition:
        """Reconoce una linea o recorte manuscrito con TrOCR."""
        start = time.perf_counter()
        rgb = load_document_image(image)
        processor, model, device = self._ensure_loaded()

        import torch

        encoded = processor(images=rgb, return_tensors="pt")
        raw_pixels = (
            encoded.pixel_values if hasattr(encoded, "pixel_values") else encoded["pixel_values"]
        )
        pixel_values = raw_pixels.to(device)
        with torch.no_grad():
            outputs = model.generate(
                pixel_values,
                num_beams=self.num_beams,
                max_new_tokens=self.max_new_tokens,
                return_dict_in_generate=True,
                output_scores=True,
            )

        if hasattr(outputs, "sequences"):
            sequences = outputs.sequences
            scores = getattr(outputs, "scores", None)
        else:
            sequences = outputs
            scores = None

        confidence = 1.0
        if scores:
            step_probs: list[float] = []
            for step_logits in scores:
                probs = torch.softmax(step_logits, dim=-1)
                step_probs.append(float(probs.max(dim=-1).values.mean().item()))
            if step_probs:
                confidence = _clamp_confidence(sum(step_probs) / len(step_probs))

        decoded = processor.batch_decode(sequences, skip_special_tokens=True)
        text = str(decoded[0]).strip() if decoded else ""
        latency_ms = (time.perf_counter() - start) * 1000.0
        return Recognition(
            text=text,
            confidence=confidence,
            engine=f"trocr:{self.model_id}",
            latency_ms=latency_ms,
        )

    def detect_and_recognize(self, image: Any) -> list[TextRegion]:
        """Expone una region unica de imagen completa para compatibilidad con `OCREngine`."""
        rgb = load_document_image(image)
        rec = self.recognize(rgb)
        return [
            TextRegion(
                region_id="r000",
                bbox=(0.0, 0.0, float(rgb.width), float(rgb.height)),
                text=rec.text,
                confidence=rec.confidence,
                engine=rec.engine,
            )
        ]
