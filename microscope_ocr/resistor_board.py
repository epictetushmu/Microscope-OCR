"""Rotated component regions and saved inspections of a captured image."""

from dataclasses import dataclass, field
import math
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .ocr import OCRReading
from .resistors import Resistance, decode_bands, decode_smd


@dataclass(frozen=True)
class RotatedRegion:
    cx: float
    cy: float
    width: float
    height: float
    angle: float = 0

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.cx, self.cy, self.width, self.height, self.angle)):
            raise ValueError("Box coordinates must be finite.")
        if min(self.width, self.height) < 8:
            raise ValueError("A component box must be at least 8 × 8 pixels.")

    @classmethod
    def from_roi(cls, roi):
        x0, y0, x1, y1 = roi
        return cls((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)

    @classmethod
    def from_quad(cls, quad, image):
        """Recover the editable box from the detector's ordered crop corners."""
        points = np.asarray(quad, dtype=float).reshape(4, 2)
        center = points.mean(axis=0)
        horizontal, vertical = points[1] - points[0], points[3] - points[0]
        angle = math.degrees(math.atan2(horizontal[1], horizontal[0]))
        region = cls(*map(float, center), max(8., float(np.linalg.norm(horizontal)) + 1),
                     max(8., float(np.linalg.norm(vertical)) + 1), angle)
        if region.inside(image):
            return region
        h, w = image.shape[:2]
        x, y = np.clip(np.floor(points.min(axis=0)), (0, 0), (w - 8, h - 8))
        right, bottom = np.clip(np.ceil(points.max(axis=0)) + 1, (x + 8, y + 8), (w, h))
        return cls.from_roi(tuple(map(float, (x, y, right, bottom))))

    def corners(self):
        points = np.array([[-self.width / 2, -self.height / 2], [self.width / 2, -self.height / 2],
                           [self.width / 2, self.height / 2], [-self.width / 2, self.height / 2]])
        radians = math.radians(self.angle)
        rotation = np.array([[math.cos(radians), -math.sin(radians)], [math.sin(radians), math.cos(radians)]])
        return points @ rotation.T + (self.cx, self.cy)

    def inside(self, image):
        h, w = image.shape[:2]
        points = self.corners()
        return bool(np.all(points >= -1e-6) and np.all(points[:, 0] <= w + 1e-6) and np.all(points[:, 1] <= h + 1e-6))

    def crop(self, image):
        if not self.inside(image):
            raise ValueError("Keep every corner of the component box inside the image.")
        w, h = max(8, round(self.width)), max(8, round(self.height))
        destination = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        transform = cv2.getPerspectiveTransform(self.corners().astype(np.float32), destination)
        return cv2.warpPerspective(image, transform, (w, h), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)

    def metadata(self):
        return dict(cx=self.cx, cy=self.cy, width=self.width, height=self.height, angle=self.angle,
                    corners=self.corners().tolist())

    @classmethod
    def from_metadata(cls, data):
        return cls(**{key: float(data[key]) for key in ("cx", "cy", "width", "height", "angle")})


@dataclass
class InspectionComponent:
    ref: str
    kind: str
    region: RotatedRegion
    band_count: int = 4
    bands: list = field(default_factory=lambda: [None] * 4)
    code: str = ""
    scheme: str = "auto"
    value: Resistance | None = None
    reading: OCRReading | None = None
    confirmed: bool = False
    revision: int = 0
    part: str = ""
    marking: str = ""
    unread: bool = False
    detected_crop: np.ndarray | None = field(default=None, repr=False)
    detection_mask: np.ndarray | None = field(default=None, repr=False)
    detection: dict = field(default_factory=dict)
    band_preview: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        if not re.fullmatch(r"[UR][1-9]\d*", self.ref) or self.kind not in ("IC", "THT", "SMD"):
            raise ValueError("Invalid component reference or type.")
        if self.band_count not in (3, 4, 5, 6):
            raise ValueError("Choose 3, 4, 5, or 6 bands.")

    def calculate(self):
        if self.kind == "IC":
            return None
        try:
            if self.kind == "THT":
                if len(self.bands) != self.band_count or any(color is None for color in self.bands):
                    raise ValueError("Choose every band color.")
                self.value = decode_bands(self.bands)
            else:
                self.value = decode_smd(self.code, self.scheme)
        except ValueError:
            self.value = None
            self.confirmed = False
            raise
        return self.value

    def invalidate_geometry(self, region):
        self.region = region
        self.clear_reading()

    def clear_reading(self):
        self.revision += 1
        self.confirmed, self.unread = False, False
        self.value = self.reading = self.detected_crop = self.detection_mask = self.band_preview = None
        self.detection = {}
        self.code, self.bands = "", [None] * self.band_count
        self.part = self.marking = ""

    def crop(self, image):
        return self.detected_crop if self.detected_crop is not None else self.region.crop(image)

    @property
    def ready_to_confirm(self):
        return bool(self.part.strip()) if self.kind == "IC" else self.value is not None

    @property
    def status(self):
        if self.confirmed:
            return "Confirmed"
        if self.unread:
            return "Unread"
        if self.ready_to_confirm or self.reading is not None:
            return "Review"
        return "To read"

    @property
    def display_value(self):
        if self.unread:
            return "Unread"
        if self.kind == "IC":
            return self.part.strip()
        return self.value.label if self.value else ""

    def label(self):
        label = f"{self.ref} · {self.display_value or self.kind}"
        if not (self.confirmed or self.unread):
            label += f" · {self.status.lower()}"
        return label

    def metadata(self, folder="components"):
        reading = self.reading
        return dict(ref=self.ref, kind=self.kind, region=self.region.metadata(), band_count=self.band_count,
                    bands=list(self.bands), code=self.code, scheme=self.scheme, confirmed=self.confirmed,
                    part=self.part.strip(), marking=self.marking, unread=self.unread, status=self.status,
                    value=self.value.metadata() if self.value else None,
                    raw_ocr_text=reading.text if reading else "", ocr_candidates=reading.candidates if reading else [],
                    ocr_confidence=reading.confidence if reading else 0, ocr_rotation=reading.rotation if reading else 0,
                    preprocessing=reading.variant if reading else "",
                    crop_file=f"{folder}/{self.ref}-crop.png",
                    ocr_file=f"{folder}/{self.ref}-ocr.png" if reading else None,
                    exact_detection_crop=self.detected_crop is not None,
                    mask_file=f"{folder}/{self.ref}-mask.png" if self.detection_mask is not None else None,
                    detection=dict(self.detection))

    @classmethod
    def restore(cls, image, data, directory=None):
        region = RotatedRegion.from_metadata(data["region"])
        if not region.inside(image):
            raise ValueError("A saved component box is outside the image.")
        component = cls(data["ref"], data["kind"], region, int(data.get("band_count", 4)),
                        list(data.get("bands", [])), data.get("code", ""), data.get("scheme", "auto"),
                        part=data.get("part", ""), marking=data.get("marking", ""), unread=bool(data.get("unread")))

        def artifact(kind, flags):
            if directory is None:
                return None
            for folder in ("components", "resistors"):
                path = directory / folder / f"{component.ref}-{kind}.png"
                if path.is_file():
                    pixels = cv2.imread(str(path), flags)
                    if pixels is not None:
                        return pixels
            return None

        if data.get("exact_detection_crop"):
            component.detected_crop = artifact("crop", cv2.IMREAD_COLOR)
        if data.get("mask_file"):
            component.detection_mask = artifact("mask", cv2.IMREAD_GRAYSCALE)
            if component.detection_mask is None and directory is not None:
                legacy_mask = directory / "mask.png"
                if legacy_mask.is_file():
                    component.detection_mask = cv2.imread(str(legacy_mask), cv2.IMREAD_GRAYSCALE)
        component.detection = dict(data.get("detection", {}))
        has_reading = data.get("raw_ocr_text") or data.get("ocr_candidates") or data.get("ocr_file")
        if has_reading and component.kind != "THT":
            processed = artifact("ocr", cv2.IMREAD_GRAYSCALE)
            if processed is None and directory is not None and not data.get("ocr_file"):
                old_ocr = directory / "ocr-input.png"
                if old_ocr.is_file():
                    processed = cv2.imread(str(old_ocr), cv2.IMREAD_GRAYSCALE)
            if processed is None:
                processed = cv2.cvtColor(component.crop(image), cv2.COLOR_BGR2GRAY)
            component.reading = OCRReading(data.get("raw_ocr_text", ""), data.get("ocr_confidence", 0),
                data.get("ocr_rotation", 0), data.get("preprocessing", "SMD OCR"), processed, data.get("ocr_candidates", []))
        try:
            component.calculate()
        except ValueError:
            pass
        component.confirmed = bool(data.get("confirmed") and component.ready_to_confirm and not component.unread)
        return component


# The previous resistor workbench and saved test fixtures use this name.
BoardResistor = InspectionComponent


def board_overlay(image, resistors):
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    h, w = image.shape[:2]
    size = max(12, round(max(w, h) / 65))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        font = ImageFont.load_default(size=size)
    for resistor in resistors:
        corners = resistor.region.corners()
        points = [tuple(point) for point in corners]
        color = "#68e1bf" if resistor.confirmed else "#f2ba6e"
        draw.line(points + [points[0]], fill=color, width=max(2, round(max(w, h) / 450)))
        label = resistor.label()
        bounds = draw.textbbox((0, 0), label, font=font)
        tw, th = bounds[2] - bounds[0], bounds[3] - bounds[1]
        left = max(0, min(float(corners[:, 0].min()), w - tw - 12))
        top = max(0, float(corners[:, 1].min()) - th - 14)
        draw.rectangle((left, top, min(w - 1, left + tw + 12), min(h - 1, top + th + 10)), fill="#10251d")
        draw.text((left + 6 - bounds[0], top + 5 - bounds[1]), label, font=font, fill=color)
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def make_board_scan(image, source, resistors, title="", notes="", elapsed=0):
    from .engine import ScanResult
    if not resistors or not all(item.confirmed and item.value for item in resistors):
        raise ValueError("Confirm every resistor before saving the image.")
    refs = [item.ref for item in resistors]
    if len(set(refs)) != len(refs):
        raise ValueError("Resistor references must be unique.")
    artifacts, records = {}, []
    for item in resistors:
        crop = item.region.crop(image)
        record = item.metadata("resistors")
        record["ocr_file"] = f"resistors/{item.ref}-ocr.png"
        artifacts[record["crop_file"]] = crop
        artifacts[record["ocr_file"]] = item.reading.processed if item.reading else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        records.append(record)
    text = "\n\n".join(f"{item.label()}\n{item.value.code}\n{item.value.calculation}" for item in resistors)
    first = resistors[0]
    title = title.strip() or f"{len(resistors)} resistor" + ("s" if len(resistors) != 1 else "")
    reading = OCRReading(text, 0, 0, "Confirmed resistor board", artifacts[records[0]["ocr_file"]], [title])
    return ScanResult(image.copy(), board_overlay(image, resistors), first.region.crop(image), reading, source,
        f"Resistor board · {len(resistors)} confirmed", round(elapsed, 2),
        metadata=dict(component_type="resistor_board", resistors=records, board_name=title, board_notes=notes),
        artifacts=artifacts)


def make_inspection_scan(image, source, components, title="", notes="", elapsed=0):
    from .engine import ScanResult

    refs = {item.ref for item in components}
    if len(refs) != len(components):
        raise ValueError("Component references must be unique.")
    artifacts, records, lines = {}, [], []
    overview_crop = image
    overview_input = None
    overview_mask = None
    for item in components:
        crop = item.crop(image)
        record = item.metadata()
        artifacts[record["crop_file"]] = crop
        if item.reading is not None:
            artifacts[record["ocr_file"]] = item.reading.processed
        if item.detection_mask is not None:
            artifacts[record["mask_file"]] = item.detection_mask
            if overview_mask is None:
                overview_mask = item.detection_mask
        records.append(record)
        lines.append(" · ".join(filter(None, (item.ref, item.kind, item.display_value, item.status))))
        if item.marking:
            lines.append(item.marking)
        if len(records) == 1:
            overview_crop = crop
            overview_input = item.reading.processed if item.reading else None
    if overview_input is None:
        overview_input = cv2.cvtColor(overview_crop, cv2.COLOR_BGR2GRAY)
    title = title.strip() or f"Inspection · {source}"
    is_draft = not components or not all(item.confirmed for item in components)
    reading = OCRReading("\n".join(lines), 0, 0, "Inspection summary", overview_input, [title])
    method = "Inspection draft" if is_draft else "Reviewed inspection"
    return ScanResult(image.copy(), board_overlay(image, components), overview_crop, reading, source,
        method, round(elapsed, 2), mask=overview_mask, metadata=dict(component_type="inspection", components=records,
        board_name=title, board_notes=notes), artifacts=artifacts)
