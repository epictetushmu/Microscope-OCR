"""Resistor marking calculations, color-band suggestions, and value overlays.

References: Vishay color code chart (20143/colorcod.pdf) and Yageo
Chip Resistor Surface Mount Marking, table 2 (EIA-96). Image colors are
suggestions; the operator confirms the band order or printed code.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DIGITS = dict(zip("black brown red orange yellow green blue violet gray white".split(), range(10)))
MULTIPLIERS = {**{color: 10.0 ** digit for color, digit in DIGITS.items()}, "gold": 0.1, "silver": 0.01}
TOLERANCES = dict(brown=1, red=2, green=0.5, blue=0.25, violet=0.1, gray=0.05, gold=5, silver=10)
TEMP_COEFFICIENTS = dict(black=250, brown=100, red=50, orange=15, yellow=25, green=20, blue=10, violet=5, gray=1)
COLOR_HEX = dict(black="#181818", brown="#794324", red="#d63838", orange="#ef862b", yellow="#ead43b",
                 green="#3c9b58", blue="#3677c9", violet="#9856b1", gray="#888888", white="#eeeeee",
                 gold="#b39a41", silver="#bdc6cc")
E96 = (
    100, 102, 105, 107, 110, 113, 115, 118, 121, 124, 127, 130,
    133, 137, 140, 143, 147, 150, 154, 158, 162, 165, 169, 174,
    178, 182, 187, 191, 196, 200, 205, 210, 215, 221, 226, 232,
    237, 243, 249, 255, 261, 267, 274, 280, 287, 294, 301, 309,
    316, 324, 332, 340, 348, 357, 365, 374, 383, 392, 402, 412,
    422, 432, 442, 453, 464, 475, 487, 499, 511, 523, 536, 549,
    562, 576, 590, 604, 619, 634, 649, 665, 681, 698, 715, 732,
    750, 768, 787, 806, 825, 845, 866, 887, 909, 931, 953, 976,
)
EIA_MULTIPLIERS = dict(Y=0.01, X=0.1, A=1, B=10, C=100, D=1000, E=10000, F=100000)


def format_resistance(ohms: float) -> str:
    for divisor, unit in ((1e9, "GΩ"), (1e6, "MΩ"), (1e3, "kΩ"), (1, "Ω")):
        if ohms >= divisor or divisor == 1:
            if 0 < ohms < 1:
                return f"{ohms * 1000:.6g} mΩ"
            return f"{ohms / divisor:.6g} {unit}"


@dataclass(frozen=True)
class Resistance:
    ohms: float
    tolerance: float | None
    calculation: str
    code: str
    temp_coefficient: int | None = None

    @property
    def label(self):
        text = format_resistance(self.ohms)
        if self.tolerance is not None:
            text += f" ±{self.tolerance:g}%"
        if self.temp_coefficient is not None:
            text += f" · {self.temp_coefficient} ppm/K"
        return text

    def metadata(self):
        return dict(ohms=self.ohms, tolerance_percent=self.tolerance,
                    temperature_coefficient_ppm=self.temp_coefficient,
                    code=self.code, calculation=self.calculation, label=self.label)


def decode_bands(colors) -> Resistance:
    bands = [str(color).lower().replace("grey", "gray") for color in colors]
    if len(bands) not in (3, 4, 5, 6):
        raise ValueError("Choose 3, 4, 5, or 6 color bands.")
    digits = 2 if len(bands) <= 4 else 3
    if any(color not in DIGITS for color in bands[:digits]):
        raise ValueError("Digit bands must be black through white; gold and silver are multipliers or tolerance bands.")
    if bands[0] == "black":
        raise ValueError("The first digit cannot be black. Check the reading direction.")
    significant = int("".join(str(DIGITS[color]) for color in bands[:digits]))
    if bands[digits] not in MULTIPLIERS:
        raise ValueError("Choose a multiplier color.")
    multiplier = MULTIPLIERS[bands[digits]]
    tolerance = 20 if len(bands) == 3 else TOLERANCES.get(bands[digits + 1])
    if tolerance is None:
        raise ValueError("Invalid tolerance color. Check the last band or reverse the order.")
    temp = None
    if len(bands) == 6:
        temp = TEMP_COEFFICIENTS.get(bands[-1])
        if temp is None:
            raise ValueError("Choose a supported temperature coefficient color.")
    return Resistance(significant * multiplier, tolerance,
                      f"{significant} × {multiplier:g} Ω", " · ".join(bands), temp)


def decode_smd(code: str, scheme="auto") -> Resistance:
    code = re.sub(r"\s+", "", code).upper()
    if not code:
        raise ValueError("Read or enter the printed resistor code first.")
    if scheme not in ("auto", "digits", "r", "eia96"):
        raise ValueError("Unknown SMD marking scheme.")
    if scheme in ("auto", "digits") and re.fullmatch(r"0{1,4}", code):
        return Resistance(0, None, "Zero-ohm jumper", code)
    if scheme in ("auto", "r") and re.fullmatch(r"\d*R\d*", code) and any(c.isdigit() for c in code):
        value = float(code.replace("R", "."))
        return Resistance(value, None, f"R is the decimal point: {value:g} Ω", code)
    if scheme in ("auto", "digits") and re.fullmatch(r"\d{3,4}", code):
        significant, exponent = int(code[:-1]), int(code[-1])
        return Resistance(float(significant * 10 ** exponent), None,
                          f"{significant} × 10^{exponent} Ω", code)
    if scheme in ("auto", "eia96") and re.fullmatch(r"\d{2}[YXABCDEF]", code):
        index = int(code[:2])
        if not 1 <= index <= 96:
            raise ValueError("An EIA-96 index must be between 01 and 96.")
        significant, multiplier = E96[index - 1], EIA_MULTIPLIERS[code[-1]]
        # EIA-96 specifies a value; the package marking alone does not establish tolerance.
        return Resistance(significant * multiplier, None,
                          f"EIA-96 {code[:2]} → {significant}; {code[-1]} → ×{multiplier:g} Ω", code)
    raise ValueError("Unsupported code. Use 3/4 digits (472, 1001), R notation (4R7, R100), or EIA-96 (01C).")


def classify_color(bgr) -> str:
    h, s, v = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
    if v < 65:
        return "black"
    if s < 45:
        return "white" if v > 220 else "silver" if v > 155 else "gray"
    if 159 <= h < 176:
        return "violet"
    if h < 8 or h >= 176:
        return "brown" if v < 113 else "red"
    if h < 22:
        if h >= 13 and s <= 170:
            return "gold"
        return "brown" if v < 135 else "orange"
    if h < 36:
        return "gold" if v < 210 and s < 185 else "yellow"
    if h < 86:
        return "green"
    if h < 130:
        return "blue"
    return "violet"


def orient_resistor(crop, angle=0):
    """Make the long axis horizontal, with an optional operator angle correction."""
    image = crop.copy()
    if image.shape[0] > image.shape[1]:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if angle:
        h, w = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
        width, height = int(h * sin + w * cos), int(h * cos + w * sin)
        matrix[:, 2] += ((width - w) / 2, (height - h) / 2)
        image = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    if image.shape[1] > 1200:
        image = cv2.resize(image, (1200, max(1, round(image.shape[0] * 1200 / image.shape[1]))))
    return image


@dataclass
class BandSuggestion:
    colors: list[str]
    preview: np.ndarray
    spans: list[tuple[int, int]]
    message: str


def suggest_bands(crop, count=4, angle=0) -> BandSuggestion:
    """Find central stripes unlike the dominant body color in a tightly boxed body.

    This deliberately reports a failed/ambiguous count instead of manufacturing
    missing bands. Metallic colors and lighting need operator review.
    """
    image = orient_resistor(crop, angle)
    h, w = image.shape[:2]
    if h < 8 or w < 24:
        raise ValueError("Select a larger, focused resistor body.")
    profile = np.median(image[max(0, int(h * .35)):max(1, int(h * .65))], axis=0).astype(np.uint8)
    profile = cv2.GaussianBlur(profile[None, :, :], (3, 1), 0)[0]
    lab = cv2.cvtColor(profile[None, :, :], cv2.COLOR_BGR2LAB)[0].astype(float)
    central = lab[int(w * .05):max(int(w * .05) + 1, int(w * .95))]
    bins = (central // 24).astype(int)
    keys, counts = np.unique(bins, axis=0, return_counts=True)
    body = np.median(central[np.all(bins == keys[counts.argmax()], axis=1)], axis=0)
    distance = np.linalg.norm(lab - body, axis=1)
    margin = max(1, int(w * .025))
    kernel = np.ones((1, max(1, int(w * .008))), np.uint8)
    spans = []
    for threshold in (35, 30, 25, 20, 17):
        selected = (distance > threshold).astype(np.uint8)
        selected[:margin] = selected[-margin:] = 0
        selected = cv2.morphologyEx(selected[None, :], cv2.MORPH_CLOSE, kernel)[0]
        edges = np.diff(np.pad(selected.astype(int), (1, 1)))
        candidates = [(int(a), int(b)) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
                      if margin < a < b < w - margin and max(2, w * .009) <= b - a <= w * .20]
        if not spans or abs(len(candidates) - count) < abs(len(spans) - count):
            spans = candidates
        if len(spans) == count:
            break
    colors = [classify_color(np.median(profile[a:b], axis=0).astype(np.uint8)) for a, b in spans]
    # A bright neutral significant band represents gray/white, rather than metal.
    if len(colors) == count:
        for i in range(2 if count <= 4 else 3):
            if colors[i] == "silver":
                colors[i] = "gray"
        try:
            decode_bands(colors)
        except ValueError:
            try:
                decode_bands(colors[::-1])
            except ValueError:
                pass
            else:
                colors, spans = colors[::-1], spans[::-1]
    preview = image.copy()
    for index, (a, b) in enumerate(spans):
        cv2.rectangle(preview, (a, int(h * .25)), (b - 1, int(h * .75)), (113, 230, 191), max(1, w // 400))
        cv2.putText(preview, str(index + 1), (a, max(12, int(h * .22))), cv2.FONT_HERSHEY_SIMPLEX,
                    max(.35, min(1.0, w / 700)), (0, 0, 255), max(1, w // 500))
    message = (f"Found {len(colors)} bands. Check every color and the reading direction."
               if len(colors) == count else
               f"Found {len(colors)} stripe candidates; expected {count}. Box the body tightly, adjust the angle, or choose the colors below.")
    return BandSuggestion(colors, preview, spans, message)


def resistor_overlay(image, roi, value: Resistance, kind):
    x0, y0, x1, y1 = map(int, roi)
    h, w = image.shape[:2]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("Select a resistor inside the image.")
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    thickness = max(2, round(max(w, h) / 450))
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="#71e6bf", width=thickness)
    label = f"{kind} · {value.label}"
    size = max(12, round(max(w, h) / 55))
    while True:
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if tw + 12 <= w or size <= 6:
            break
        size -= 1
    left = max(0, min(x0, w - tw - 12))
    top = y0 - th - 16 if y0 >= th + 16 else min(h - th - 12, y1 + 4)
    top = max(0, top)
    draw.rectangle((left, top, min(w - 1, left + tw + 12), min(h - 1, top + th + 12)), fill="#10251d")
    draw.text((left + 6 - bbox[0], top + 6 - bbox[1]), label, font=font, fill="#aaf2d8")
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def smd_text_crop(crop):
    """Exclude contrasting metal end caps before OCR, keeping the marking surface."""
    image = crop.copy()
    initial_rotation = 0
    if image.shape[0] > image.shape[1]:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        initial_rotation = 270
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w < 40 or h < 12:
        return image, initial_rotation
    middle = np.median(gray[int(h * .15):max(1, int(h * .85)), int(w * .3):int(w * .7)])
    left = np.median(gray[:, :max(1, int(w * .08))])
    right = np.median(gray[:, int(w * .92):])
    if min(abs(left - middle), abs(right - middle)) < 45 or (left - middle) * (right - middle) <= 0:
        return image, initial_rotation
    profile = np.percentile(gray[int(h * .15):int(h * .85)], 25 if middle < left else 75, axis=0)
    surface = (np.abs(profile - middle) < min(abs(left - middle), abs(right - middle)) * .45).astype(np.uint8)
    surface = cv2.morphologyEx(surface[None, :], cv2.MORPH_CLOSE, np.ones((1, max(1, int(w * .03))), np.uint8))[0]
    edges = np.diff(np.pad(surface.astype(int), (1, 1)))
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if a <= w // 2 < b and b - a >= w * .4:
            return image[:, a:b].copy(), initial_rotation
    return image, initial_rotation


def remove_smd_edge_glare(binary):
    """Keep inner glyphs and remove long contrast strips touching box edges."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(255 - binary)
    h, w = binary.shape
    clean = binary.copy()
    for index, (x, y, width, height, _) in enumerate(stats[1:], 1):
        horizontal = (y == 0 or y + height == h) and width > .45 * w
        vertical = (x == 0 or x + width == w) and height > .6 * h
        if horizontal or vertical:
            clean[labels == index] = 255
    return clean


def read_smd_marking(crop, settings=None, *, cancelled=lambda: False, progress=lambda message: None):
    """OCR short numeric markings, which the chip part-number ranker excludes."""
    if not shutil.which("tesseract"):
        raise RuntimeError("Tesseract is missing. Enter the code manually or install tesseract-ocr.")
    import pytesseract
    from .ocr import OCRReading
    from .processing import prepare_gray

    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    settings = settings or {}
    surface, initial_rotation = smd_text_crop(crop)
    gray = prepare_gray(surface, settings)
    binary = remove_smd_edge_glare(cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
    scale = min(4.0, 135 / min(gray.shape), 1400 / max(gray.shape))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interpolation)
    binary = cv2.resize(binary, None, fx=scale, fy=scale, interpolation=interpolation)
    readings = []
    raw = []
    orientations = range(4) if settings.get("auto_rotate", True) else range(1)
    for turns in orientations:
        progress(f"Reading SMD code · orientation {turns + 1}/{len(orientations)}")
        for variant, pixels in (("Grayscale", gray), ("Threshold", binary)):
            for psm in (7, 8):
                if cancelled():
                    raise InterruptedError("SMD reading cancelled")
                processed = np.ascontiguousarray(np.rot90(pixels, turns))
                processed = cv2.copyMakeBorder(processed, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
                data = pytesseract.image_to_data(processed, output_type=pytesseract.Output.DICT, timeout=10,
                    config=f"--psm {psm} --dpi 300 -c tessedit_char_whitelist=0123456789RYXABCDEF")
                words = [(word.strip(), float(conf)) for word, conf in zip(data["text"], data["conf"])
                         if word.strip() and float(conf) >= 0]
                text = " ".join(word for word, _ in words)
                if text and text not in raw:
                    raw.append(text)
                tokens = list(dict.fromkeys([text.replace(" ", ""), *[word for word, _ in words]]))
                for code in tokens:
                    try:
                        decoded = decode_smd(code)
                    except ValueError:
                        continue
                    confidence = sum(conf for _, conf in words) / max(1, len(words))
                    readings.append((decoded.code, confidence, (turns * 90 + initial_rotation) % 360, f"{variant} · PSM {psm}", processed))
    if cancelled():
        raise InterruptedError("SMD reading cancelled")
    if not readings:
        return OCRReading("\n".join(raw), 0, 0, "SMD OCR · no supported code", gray, [])
    # Agreement across passes helps avoid a single confident sideways reading.
    votes = {}
    for code, confidence, rotation, variant, pixels in readings:
        votes[code] = votes.get(code, 0) + 1
    readings.sort(key=lambda item: min(4, votes[item[0]]) * 12 + item[1], reverse=True)
    best = readings[0]
    candidates = list(dict.fromkeys(item[0] for item in readings))[:8]
    return OCRReading("\n".join(raw), round(best[1], 1), best[2], best[3], best[4], candidates)


def make_resistor_scan(image, source, roi, value, kind, *, bands=None, reading=None, angle=0, elapsed=0):
    from .engine import ScanResult
    from .ocr import OCRReading

    x0, y0, x1, y1 = map(int, roi)
    annotated = resistor_overlay(image, roi, value, kind)
    crop = image[y0:y1, x0:x1].copy()
    information = dict(component_type="resistor", roi=list(roi), resistor={
        **value.metadata(), "kind": kind, "bands": list(bands or []), "confirmed": True,
        "angle_degrees": angle, "raw_ocr_text": reading.text if reading else "",
        "ocr_candidates": reading.candidates if reading else [],
    })
    text = f"{kind} resistor\n{value.label}\n{value.code}\n{value.calculation}"
    result_reading = OCRReading(text, reading.confidence if reading else 0,
        reading.rotation if reading else 0, reading.variant if reading else "Operator-confirmed color bands",
        reading.processed.copy() if reading else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), [format_resistance(value.ohms)])
    crop = np.ascontiguousarray(np.rot90(crop, result_reading.rotation // 90))
    return ScanResult(image.copy(), annotated, crop, result_reading, source, f"{kind} resistor · confirmed value",
                      round(elapsed, 2), metadata=information)
