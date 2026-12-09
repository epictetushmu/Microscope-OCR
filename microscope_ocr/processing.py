"""Shared, array-safe versions of the earlier image-processing experiments."""

import cv2
import numpy as np

PROCESSING_DEFAULTS = dict(crop_strategy="hybrid", mask_mode="both", darkness=80,
                           gray_similarity=25, gray_ceiling=170, ocr_filter="none",
                           filter_kernel=3, ocr_polarity="auto", adaptive_threshold=False,
                           uppercase_only=False, auto_rotate=True, brightness=0, contrast=100)


def color_mask(image, *, darkness=80, similarity=25, gray_ceiling=170, mode="both"):
    """Select dark/neutral pixels without uint8 subtraction wrapping at zero."""
    channels = image.astype(np.int16)
    maximum, minimum = channels.max(axis=2), channels.min(axis=2)
    black = maximum < darkness
    gray = (maximum - minimum <= similarity) & (maximum <= gray_ceiling) & ~black
    selected = black | gray if mode == "both" else black if mode == "black" else gray
    return np.uint8(selected) * 255


def settings_mask(image, settings):
    return color_mask(image, darkness=settings.get("darkness", 80),
                      similarity=settings.get("gray_similarity", 25),
                      gray_ceiling=settings.get("gray_ceiling", 170),
                      mode=settings.get("mask_mode", "both"))


def filter_image(gray, settings):
    kernel = int(settings.get("filter_kernel", 3))
    if kernel not in (3, 5, 7):
        raise ValueError("Filter size must be 3, 5, or 7")
    choice = settings.get("ocr_filter", "none")
    if choice == "median":
        return cv2.medianBlur(gray, kernel)
    if choice == "mean":
        return cv2.blur(gray, (kernel, kernel))
    if choice == "bilateral":
        return cv2.bilateralFilter(gray, kernel, 60, 60)
    return gray.copy()


def prepare_gray(image, settings):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    gray = filter_image(gray, settings)
    polarity = settings.get("ocr_polarity", "auto")
    if polarity == "light" or (polarity == "auto" and np.median(gray) < 128):
        gray = cv2.bitwise_not(gray)
    # Adjust the displayed polarity so moving Brightness right always makes the
    # preview lighter, including when light-on-dark text was inverted above.
    brightness = max(-100, min(100, int(settings.get("brightness", 0))))
    contrast = max(50, min(200, int(settings.get("contrast", 100)))) / 100
    gray = np.clip((gray.astype(np.float32) - 128) * contrast + 128 + brightness, 0, 255).astype(np.uint8)
    return gray


def mask_candidates(image, settings, limit=None):
    """Return plausible package masks at a bounded working resolution."""
    height, width = image.shape[:2]
    scale = min(1.0, 900 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA) if scale < 1 else image
    mask = settings_mask(small, settings)
    restriction = None
    if limit is not None:
        restriction = cv2.resize(np.uint8(limit > 0) * 255, size, interpolation=cv2.INTER_NEAREST)
        mask = cv2.bitwise_and(mask, restriction)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if restriction is not None:
        mask = cv2.bitwise_and(mask, restriction)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:30]:
        if cv2.contourArea(contour) < small.shape[0] * small.shape[1] * 0.01:
            continue
        candidate = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(candidate, [contour], -1, 255, cv2.FILLED)
        if restriction is not None:
            candidate = cv2.bitwise_and(candidate, restriction)
        yield small, candidate


def image_statistics(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    histogram = np.bincount(gray.ravel(), minlength=256)
    return dict(minimum=int(gray.min()), maximum=int(gray.max()), mean=float(gray.mean()),
                median=float(np.median(gray)), std=float(gray.std()), peak=int(histogram.argmax()),
                histogram=histogram)
