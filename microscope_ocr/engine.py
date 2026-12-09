"""One reproducible inspection, independent of the desktop interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable

import cv2
import numpy as np

from chip_pipeline import ChipDetector, DEFAULT_MODEL, YOLOE_MODEL, annotate
from .ocr import OCRReading, recognize_text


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


class ScanEngine:
    def __init__(self):
        self.detector = None
        self.key = None

    def analyze(self, image: np.ndarray, source: str, settings: dict, roi=None,
                cancelled: Callable[[], bool] = lambda: False,
                progress: Callable[[str], None] = lambda message: None) -> ScanResult:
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
                crop, mask = chip.crop, chip.mask
                annotated = annotate(original, [chip])
                method = "Automatic chip crop"
                metadata.update(mask_confidence=chip.confidence, geometry_score=chip.geometry_score,
                                body_quad=chip.body_quad.tolist(), label=chip.label)
            else:
                crop, method = original.copy(), "Full image · no chip boundary found"
        if cancelled():
            raise InterruptedError("Scan cancelled")
        reading = recognize_text(crop, cancelled=cancelled, progress=progress)
        # Show and save the crop in the orientation that OCR actually used.
        crop = np.ascontiguousarray(np.rot90(crop, reading.rotation // 90))
        return ScanResult(original, annotated, crop, reading, source, method,
                          round(perf_counter() - started, 2), mask, metadata)
