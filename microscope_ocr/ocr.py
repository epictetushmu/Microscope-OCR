"""Orientation-aware OCR for light markings on dark component packages."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
import os
import re
import shutil
from typing import Callable

import cv2
import numpy as np

from .processing import prepare_gray


@dataclass
class OCRReading:
    text: str
    confidence: float
    rotation: int
    variant: str
    processed: np.ndarray
    candidates: list[str]


def part_candidates(text: str) -> list[str]:
    """Suggestions from markings, not verified component identifications."""
    candidates = []
    for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9./-]{2,}", text):
        token = token.strip("./-").upper()
        if len(token) >= 4 and any(c.isalpha() for c in token) and any(c.isdigit() for c in token):
            if token not in candidates:
                candidates.append(token)
    return candidates


def recognize_text(image: np.ndarray, *, settings: dict | None = None,
                   cancelled: Callable[[], bool] = lambda: False,
                   progress: Callable[[str], None] = lambda message: None) -> OCRReading:
    if not shutil.which("tesseract"):
        raise RuntimeError("Tesseract is missing. Install tesseract-ocr and restart the app.")
    import pytesseract

    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    settings = settings or {}
    gray = prepare_gray(image, settings)
    scale = min(3.0, max(1.0, 240 / min(gray.shape)), 1600 / max(gray.shape))
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    variants = [("Grayscale", gray), ("Contrast", contrast), ("Threshold", threshold)]
    if settings.get("adaptive_threshold", False):
        variants.append(("Adaptive threshold", cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 9)))
    whitelist = " -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-./" if settings.get("uppercase_only") else ""
    readings = []
    rotations = range(4) if settings.get("auto_rotate", True) else range(1)
    for turns in rotations:
        progress(f"Reading markings · orientation {turns + 1}/{len(rotations)}")
        for name, pixels, psm in [(f"{name} · PSM {psm}", pixels, psm)
                                  for name, pixels in variants for psm in (6, 11)]:
            if cancelled():
                raise InterruptedError("Scan cancelled")
            processed = np.ascontiguousarray(np.rot90(pixels, turns))
            processed = cv2.copyMakeBorder(processed, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
            data = pytesseract.image_to_data(processed, config=f"--psm {psm} --dpi 300{whitelist}",
                                             output_type=pytesseract.Output.DICT, timeout=15)
            words = []
            lines = {}
            for i, word in enumerate(data["text"]):
                word = word.strip()
                confidence = float(data["conf"][i])
                characters = sum(c.isalnum() for c in word)
                if characters < 2 or confidence < 0:
                    continue
                words.append((confidence, characters, word))
                key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
                lines.setdefault(key, []).append(word)
            count = sum(length for _, length, _ in words)
            confidence = sum(conf * length for conf, length, _ in words) / max(1, count)
            # Reward complete mixed letter/digit markings, rather than a single
            # confident speck or many short fragments from a sideways reading.
            part_words = [(conf, length) for conf, length, word in words if part_candidates(word)]
            score = (0.6 * confidence * min(1, count / 6)
                     + sum(conf * min(length, 16) for conf, length in part_words) / 20
                     + sum(min(length, 16) for _, length in part_words))
            text = "\n".join(" ".join(line) for line in lines.values())
            reading = OCRReading(text, round(confidence, 1), turns * 90, name, processed, part_candidates(text))
            readings.append((score, reading))
    def rank(candidate):
        score, reading = candidate
        # Agreement across preprocessing variants is useful when engraved part
        # numbers have lower OCR confidence than upside-down nonsense.
        if reading.candidates:
            for _, other in readings:
                if other is reading or other.rotation != reading.rotation:
                    continue
                if any(SequenceMatcher(None, token, alternative).ratio() >= 0.8
                       for token in reading.candidates for alternative in other.candidates):
                    score += 12
        return score
    ordered = sorted(readings, key=rank, reverse=True)
    best = ordered[0][1]
    same_direction = [reading.candidates for _, reading in ordered
                      if reading.rotation == best.rotation and reading.candidates]
    leading_votes = Counter(candidates[0] for candidates in same_direction)
    exact_votes = Counter(token for candidates in same_direction for token in candidates)
    # Rank printed part suggestions by agreement without changing the raw OCR.
    # One highly scored pass can insert a character into an otherwise stable code.
    best.candidates = sorted(exact_votes, key=lambda token: (-leading_votes[token], -exact_votes[token]))[:8]
    return best
