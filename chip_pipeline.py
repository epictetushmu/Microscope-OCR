"""YOLO-based masks, OpenCV deskewing, and rectangular crops for OCR.

Run without a desktop: python chip_pipeline.py images --output outputs
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / ".models" / "FastSAM-s.pt"
YOLOE_MODEL = ROOT / ".models" / "yoloe-26s-seg.pt"
DEFAULT_REFERENCE = ROOT / "images" / "img2.jpg"
DEFAULT_REFERENCE_BOX = (43, 94, 255, 194)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".avif"}


def load_image(path: str | Path) -> np.ndarray:
    """Respect EXIF orientation and use Pillow's AVIF support when available."""
    try:
        import pillow_avif  # noqa: F401; registers AVIF on older Pillow releases
    except ImportError:
        pass
    with Image.open(path) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def largest_mask_rectangle(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Largest all-foreground rectangle, in O(height * width), with exclusive ends.

    Each row extends a histogram of consecutive foreground pixels. A monotonic
    stack finds its largest rectangle. Unlike checking a few edge points, every
    pixel of the returned region belongs to the deskewed mask.
    """
    heights = np.zeros(mask.shape[1], dtype=np.int32)
    best_area, best = 0, None
    for y, row in enumerate(mask):
        heights = np.where(row != 0, heights + 1, 0)
        stack = []
        for x, height in enumerate(heights.tolist() + [0]):
            start = x
            while stack and stack[-1][1] > height:
                left, previous_height = stack.pop()
                area = previous_height * (x - left)
                if area > best_area:
                    best_area = area
                    best = (left, y - previous_height + 1, x, y + 1)
                start = left
            if height and (not stack or stack[-1][1] < height):
                stack.append((start, height))
    return best


@dataclass
class Chip:
    label: str
    confidence: float
    mask: np.ndarray
    outer_quad: np.ndarray
    body_quad: np.ndarray
    crop: np.ndarray
    text: str | None = None
    geometry_score: float | None = None


def rank_chip_masks(image: np.ndarray, masks: np.ndarray) -> list[tuple[int, float]]:
    """Rank class-agnostic masks for a prominent dark rectangular IC package.

    This is a geometric/appearance heuristic, not a component classifier. Scores
    are not probabilities. Small lettering, long traces, and green PCB regions
    score below large, neutral, dark packages in microscope close-ups.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    ranked = []
    for index, mask in enumerate(masks):
        binary = np.uint8(mask > 0) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        fraction = area / binary.size
        _, (width, height), _ = cv2.minAreaRect(contour)
        if fraction < 0.015 or min(width, height) < 8 or max(width, height) / min(width, height) > 8:
            continue
        x, y, bounding_width, bounding_height = cv2.boundingRect(contour)
        edge_x, edge_y = max(2, round(image.shape[1] * 0.03)), max(2, round(image.shape[0] * 0.03))
        edge_contacts = sum((x <= edge_x, y <= edge_y,
                             x + bounding_width >= image.shape[1] - edge_x,
                             y + bounding_height >= image.shape[0] - edge_y))
        if edge_contacts >= 3:
            continue  # The surrounding board/background is often a large mask.
        rectangularity = area / max(1, width * height)
        if rectangularity < 0.5:
            continue
        neutral_dark = ((1 - cv2.mean(gray, mask=binary)[0] / 255)
                        * (1 - 0.8 * cv2.mean(saturation, mask=binary)[0] / 255))
        score = float(np.sqrt(fraction) * rectangularity ** 2 * neutral_dark)
        if score >= 0.05:
            ranked.append((index, score))
    return sorted(ranked, key=lambda item: item[1], reverse=True)


def refine_mask(image: np.ndarray, mask: np.ndarray, label: str, confidence: float) -> Chip | None:
    """Keep the main mask component, deskew it, and exclude leads/background."""
    binary = np.uint8(mask > 0) * 255
    if binary.shape != image.shape[:2]:
        raise ValueError("Segmentation mask must have the original image dimensions")
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 25:
        return None
    # Fill holes and remove disconnected specks; lettering is not a mask hole.
    clean = np.zeros_like(binary)
    cv2.drawContours(clean, [contour], -1, 255, cv2.FILLED)
    corners = cv2.boxPoints(cv2.minAreaRect(contour))
    center = corners.mean(axis=0)
    corners = corners[np.argsort(np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0]))]
    corners = np.roll(corners, -int(np.argmin(corners.sum(axis=1))), axis=0)
    width = np.linalg.norm(corners[1] - corners[0])
    height = np.linalg.norm(corners[2] - corners[1])
    if height > width:
        corners = np.roll(corners, -1, axis=0)
        width, height = height, width
    width, height = int(round(width)) + 1, int(round(height)) + 1
    if min(width, height) < 4:
        return None
    destination = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(np.float32(corners), destination)
    warped = cv2.warpPerspective(image, transform, (width, height))
    warped_mask = cv2.warpPerspective(clean, transform, (width, height), flags=cv2.INTER_NEAREST)
    # A small inset avoids uncertain segmentation edges and interpolation bleed.
    margin = max(1, round(min(width, height) * 0.015))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * margin + 1, 2 * margin + 1))
    inside = cv2.erode(warped_mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    rectangle = largest_mask_rectangle(inside)
    if rectangle is None:
        return None
    x0, y0, x1, y1 = rectangle
    if min(x1 - x0, y1 - y0) < 3:
        return None
    body = np.float32([[[x0, y0], [x1 - 1, y0], [x1 - 1, y1 - 1], [x0, y1 - 1]]])
    body = cv2.perspectiveTransform(body, np.linalg.inv(transform))[0]
    return Chip(label, confidence, clean, corners, body, warped[y0:y1, x0:x1].copy())


class ChipDetector:
    """Reuse a segmentation model across images.

    Default: FastSAM masks ranked by package geometry and appearance.
    YOLOE supports visual examples or optional text prompts.
    Pass reference=None and prompts=None for custom, already-trained YOLO weights.
    """

    def __init__(self, model: str | Path = DEFAULT_MODEL, *,
                 reference: str | Path | None = DEFAULT_REFERENCE,
                 reference_box=DEFAULT_REFERENCE_BOX, prompts: list[str] | None = None,
                 device: str | None = None, image_size: int = 640):
        from ultralytics import FastSAM, YOLO, YOLOE

        model = Path(model).expanduser().resolve()
        model.parent.mkdir(parents=True, exist_ok=True)
        self.is_fastsam = model.stem.lower().startswith("fastsam")
        self.model = FastSAM(str(model)) if self.is_fastsam else YOLO(str(model))
        if self.model.task != "segment":
            raise ValueError("Use instance-segmentation weights, such as yoloe-26s-seg.pt")
        self.device, self.image_size = device, image_size
        if self.is_fastsam and prompts:
            raise ValueError("--prompts requires YOLOE weights, such as --model .models/yoloe-26s-seg.pt")
        self.reference = load_image(reference) if reference is not None and not prompts and not self.is_fastsam else None
        self.reference_box = np.float32(reference_box)
        self.prompted = False
        if prompts or self.reference is not None:
            if not isinstance(self.model, YOLOE):
                raise ValueError("Text/visual prompts require YOLOE weights. Use --trained for custom YOLO weights.")
        if self.reference is not None:
            h, w = self.reference.shape[:2]
            x0, y0, x1, y1 = self.reference_box
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise ValueError("Reference box must be x0 y0 x1 y1 inside the reference image")
        if prompts:
            self.model.set_classes(prompts)

    def detect(self, image: np.ndarray, confidence: float = 0.4) -> list[Chip]:
        if not 0 < confidence <= 1:
            raise ValueError("Confidence must be greater than 0 and at most 1")
        options = dict(conf=confidence, imgsz=self.image_size, device=self.device,
                       retina_masks=True, verbose=False)
        # Bound mask memory independently of a phone photo's resolution. Predict
        # at the configured model size, then scale only selected masks back up.
        height, width = image.shape[:2]
        scale = min(1.0, self.image_size / max(height, width))
        inference_image = (cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                                      interpolation=cv2.INTER_AREA) if scale < 1 else image)
        if self.reference is not None and not self.prompted:
            # Explicit segmentation predictor is required in Ultralytics 8.4.62;
            # its default visual predictor switches to detection and loses masks.
            from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

            options.update(refer_image=self.reference, predictor=YOLOEVPSegPredictor,
                           visual_prompts={"bboxes": self.reference_box[None].copy(), "cls": np.array([0])})
        result = self.model.predict(inference_image, **options)[0]
        self.prompted = True
        if result.masks is None:
            return []
        masks = result.masks.data.cpu().numpy()
        candidates = rank_chip_masks(inference_image, masks)[:1] if self.is_fastsam else [(i, None) for i in range(len(masks))]
        chips = []
        for index, score in candidates:
            box, mask = result.boxes[index], masks[index]
            if mask.shape != image.shape[:2]:
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            label = ("chip candidate (geometry)" if self.is_fastsam else
                     "chip (visual example)" if self.reference is not None else result.names[int(box.cls.item())])
            chip = refine_mask(image, mask, label, float(box.conf.item()))
            if chip is not None:
                chip.geometry_score = score
                chips.append(chip)
        return sorted(chips, key=lambda chip: chip.confidence, reverse=True)


def annotate(image: np.ndarray, chips: list[Chip]) -> np.ndarray:
    annotated = image.copy()
    thickness = max(3, round(max(image.shape[:2]) / 300))
    for i, chip in enumerate(chips, 1):
        selected = chip.mask > 0
        annotated[selected] = (annotated[selected] * 0.7 + np.array([50, 210, 80]) * 0.3).astype(np.uint8)
        cv2.polylines(annotated, [np.int32(chip.outer_quad)], True, (255, 130, 0), thickness)
        cv2.polylines(annotated, [np.int32(chip.body_quad)], True, (0, 0, 255), thickness)
        x, y = np.int32(chip.outer_quad.min(axis=0))
        label = f"{i}: mask {chip.confidence:.2f}" if chip.confidence > 0 else f"{i}: color mask"
        cv2.putText(annotated, label, (max(0, x), max(18, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return annotated


def read_chip_text(chip: Chip) -> str:
    """Use the same orientation-aware OCR as the daily desktop workspace."""
    from microscope_ocr.ocr import recognize_text

    chip.text = recognize_text(chip.crop).text
    return chip.text


def save_results(directory: str | Path, image: np.ndarray, chips: list[Chip], **metadata) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    def write_image(name, pixels):
        path = directory / name
        if not cv2.imwrite(str(path), pixels):
            raise OSError(f"Could not write {path}")
    write_image("annotated.png", annotate(image, chips))
    records = []
    for i, chip in enumerate(chips, 1):
        crop_name, mask_name = f"chip_{i:02d}.png", f"mask_{i:02d}.png"
        write_image(crop_name, chip.crop)
        write_image(mask_name, chip.mask)
        records.append(dict(label=chip.label, confidence=chip.confidence,
                            geometry_score=chip.geometry_score,
                            outer_quad=chip.outer_quad.tolist(), body_quad=chip.body_quad.tolist(),
                            crop=crop_name, mask=mask_name, text=chip.text))
    (directory / "results.json").write_text(json.dumps({**metadata, "chips": records}, indent=2) + "\n")
    return directory


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Image or directory of images")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--confidence", type=float, default=0.4, help="Mask confidence, not component identity confidence")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="cpu, 0 (GPU), or omitted for automatic selection")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--reference-box", type=float, nargs=4, default=DEFAULT_REFERENCE_BOX,
                        metavar=("X0", "Y0", "X1", "Y1"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prompts", nargs="+", help='Text mode, e.g. --prompts "integrated circuit" "microchip"')
    mode.add_argument("--trained", action="store_true", help="Use custom trained weights without prompting")
    parser.add_argument("--ocr", action="store_true", help="Also read chip markings with Tesseract")
    args = parser.parse_args(argv)
    if not args.source.exists():
        parser.error(f"Source does not exist: {args.source}")
    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be greater than 0 and at most 1")
    if args.imgsz < 32:
        parser.error("--imgsz must be at least 32")
    if args.ocr and shutil.which("tesseract") is None:
        parser.error("--ocr requires the Tesseract executable; install tesseract-ocr first")
    paths = sorted(p for p in args.source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS) if args.source.is_dir() else [args.source]
    if not paths:
        parser.error("No supported images found")
    try:
        detector = ChipDetector(args.model, reference=None if args.trained else args.reference,
                                reference_box=args.reference_box, prompts=args.prompts,
                                device=args.device, image_size=args.imgsz)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Could not initialize segmentation: {error}\n")
    failed = False
    for path in paths:
        started = perf_counter()
        try:
            image = load_image(path)
            chips = detector.detect(image, args.confidence)
            if args.ocr:
                for chip in chips:
                    read_chip_text(chip)
            elapsed = perf_counter() - started
            directory = save_results(args.output / path.name, image, chips, source=str(path.resolve()),
                                     model=str(args.model), seconds=round(elapsed, 3))
            print(f"{path.name}: {len(chips)} chip(s), {elapsed:.2f}s -> {directory}")
            for chip in chips:
                if chip.text is not None:
                    print(f"  OCR: {chip.text or '(no text detected)'}")
        except (OSError, ValueError, RuntimeError) as error:
            failed = True
            print(f"{path.name}: ERROR: {error}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
