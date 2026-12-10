"""One reproducible inspection, independent of the desktop interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable

import cv2
import numpy as np

from chip_pipeline import ChipDetector, DEFAULT_MODEL, YOLOE_MODEL, annotate, rank_chip_masks, refine_mask
from .ocr import OCRReading, recognize_text
from .processing import mask_candidates


def classical_chip(image, settings, neural_chip=None):
    ranked = []
    limit = neural_chip.mask if neural_chip is not None else None
    for small, candidate in mask_candidates(image, settings, limit):
        scores = rank_chip_masks(small, [candidate])
        if scores:
            ranked.append((scores[0][1], candidate))
    for score, candidate in sorted(ranked, key=lambda item: item[0], reverse=True):
        mask = cv2.resize(candidate, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        if neural_chip is not None:
            mask = cv2.bitwise_and(mask, neural_chip.mask)
            retained = np.count_nonzero(mask) / max(1, np.count_nonzero(neural_chip.mask))
            if retained < 0.4:
                continue  # Reject a threshold that would discard most of the package.
        chip = refine_mask(image, mask, "Dark/gray package candidate", neural_chip.confidence if neural_chip else 0)
        if chip is not None:
            chip.geometry_score = score
            return chip
    return None


@dataclass
class ScanResult:
    original: np.ndarray
    annotated: np.ndarray
    crop: np.ndarray
    reading: OCRReading
    source: str
    method: str
    elapsed: float
    mask: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)


@dataclass
class DetectionPreview:
    original: np.ndarray
    annotated: np.ndarray
    crop: np.ndarray
    source: str
    method: str
    elapsed: float
    mask: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)
    detection_requested: bool = True


class ChipNotFoundError(RuntimeError):
    """The app asked for a chip crop, but neither detector found a boundary."""


class ScanEngine:
    def __init__(self):
        self.detector = None
        self.key = None

    def locate(self, image: np.ndarray, source: str, settings: dict, roi=None,
                cancelled: Callable[[], bool] = lambda: False,
                progress: Callable[[str], None] = lambda message: None) -> DetectionPreview:
        started = perf_counter()
        original = image.copy()
        annotated = original.copy()
        mask, metadata = None, {}
        if cancelled():
            raise InterruptedError("Scan cancelled")
        if roi is not None:
            x0, y0, x1, y1 = map(int, roi)
            h, w = image.shape[:2]
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise ValueError("Select a region inside the image")
            crop = image[y0:y1, x0:x1].copy()
            cv2.rectangle(annotated, (x0, y0), (x1 - 1, y1 - 1), (174, 224, 97), 2)
            method, metadata = "Selected region", {"roi": [x0, y0, x1, y1]}
        elif not settings.get("auto_crop", True):
            crop, method = original.copy(), "Full image"
        elif settings.get("crop_strategy", "hybrid") == "classical":
            progress("Locating the component with the dark/gray mask")
            chip = classical_chip(original, settings)
            if chip is not None:
                crop, mask = chip.crop, chip.mask
                annotated = annotate(original, [chip])
                method = "Dark/gray chip crop"
                metadata = dict(geometry_score=chip.geometry_score, body_quad=chip.body_quad.tolist())
            else:
                crop, method = original.copy(), "Full image · no chip boundary found"
        else:
            mode = settings.get("model_mode", "FastSAM")
            model_path = {"FastSAM": str(DEFAULT_MODEL), "YOLOE-26": str(YOLOE_MODEL)}.get(mode, settings.get("model_path", ""))
            if not model_path:
                raise ValueError("Choose a segmentation model in Settings")
            device = settings.get("device", "auto")
            device = None if device == "auto" else device
            key = (model_path, mode, device, settings.get("image_size", 640))
            if key != self.key:
                progress("Loading segmentation model · first use may download weights")
                self.detector, self.key = None, None
                options = {} if mode == "YOLOE-26" else {"reference": None}
                self.detector = ChipDetector(model_path, device=device, image_size=key[-1], **options)
                self.key = key
            if cancelled():
                raise InterruptedError("Scan cancelled")
            progress("Locating the component")
            chips = self.detector.detect(original, settings.get("confidence", 0.4))
            metadata = {"model": model_path, "candidate_count": len(chips),
                        "mask_threshold": settings.get("confidence", 0.4)}
            if chips:
                chip = chips[0]
                if settings.get("crop_strategy", "hybrid") == "hybrid":
                    refined = classical_chip(original, settings, chip)
                    metadata["color_refinement"] = refined is not None
                    if refined is not None:
                        chip = refined
                crop, mask = chip.crop, chip.mask
                annotated = annotate(original, [chip])
                method = "Automatic chip crop"
                metadata.update(mask_confidence=chip.confidence, geometry_score=chip.geometry_score,
                                body_quad=chip.body_quad.tolist(), label=chip.label)
            else:
                chip = classical_chip(original, settings) if settings.get("crop_strategy", "hybrid") == "hybrid" else None
                if chip is not None:
                    crop, mask = chip.crop, chip.mask
                    annotated = annotate(original, [chip])
                    method = "Dark/gray chip crop · segmentation fallback"
                    metadata.update(fallback="dark_gray", geometry_score=chip.geometry_score,
                                    body_quad=chip.body_quad.tolist())
                else:
                    crop, method = original.copy(), "Full image · no chip boundary found"
        if cancelled():
            raise InterruptedError("Scan cancelled")
        return DetectionPreview(original, annotated, crop, source, method,
                                round(perf_counter() - started, 2), mask, metadata,
                                bool(settings.get("auto_crop", True) and roi is None))

    def analyze(self, image: np.ndarray, source: str, settings: dict, roi=None,
                cancelled: Callable[[], bool] = lambda: False,
                progress: Callable[[str], None] = lambda message: None,
                on_detection: Callable[[DetectionPreview], None] = lambda preview: None,
                stop_without_box: bool = False) -> ScanResult:
        started = perf_counter()
        preview = self.locate(image, source, settings, roi, cancelled=cancelled, progress=progress)
        on_detection(preview)
        if cancelled():
            raise InterruptedError("Scan cancelled")
        if stop_without_box and preview.detection_requested and preview.mask is None:
            raise ChipNotFoundError("No chip found. Draw a region, adjust the mask, or switch Find chip OFF to read the full frame.")
        reading = recognize_text(preview.crop, settings=settings, cancelled=cancelled, progress=progress)
        # Show and save the crop in the orientation that OCR actually used.
        crop = np.ascontiguousarray(np.rot90(preview.crop, reading.rotation // 90))
        return ScanResult(preview.original, preview.annotated, crop, reading, source, preview.method,
                          round(perf_counter() - started, 2), preview.mask, preview.metadata)
