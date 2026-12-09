"""Regression checks for the integrated legacy masking and OCR controls."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from microscope_ocr.processing import color_mask, filter_image, image_statistics, prepare_gray
from microscope_ocr.engine import classical_chip
from microscope_ocr.ocr import recognize_text


class ProcessingTests(unittest.TestCase):
    def test_gray_mask_is_symmetric_under_channel_order_without_uint8_wrap(self):
        image = np.uint8([[[10, 20, 30], [30, 20, 10], [10, 100, 30]]])
        mask = color_mask(image, darkness=0, similarity=25, gray_ceiling=170, mode="gray")
        np.testing.assert_array_equal(mask, [[255, 255, 0]])

    def test_brightness_ceiling_excludes_white_and_colored_board(self):
        image = np.uint8([[[30, 30, 30], [140, 150, 145], [255, 255, 255], [30, 140, 30]]])
        np.testing.assert_array_equal(color_mask(image), [[255, 255, 0, 0]])

    def test_filters_preserve_source_and_median_removes_isolated_noise(self):
        source = np.full((21, 21), 30, np.uint8)
        source[10, 10] = 255
        original = source.copy()
        self.assertEqual(filter_image(source, {"ocr_filter": "median"})[10, 10], 30)
        self.assertLess(filter_image(source, {"ocr_filter": "mean"})[10, 10], 255)
        for option in ("none", "median", "mean", "bilateral"):
            self.assertEqual(filter_image(source, {"ocr_filter": option}).shape, source.shape)
        np.testing.assert_array_equal(source, original)

    def test_polarity_can_be_fixed_instead_of_automatic(self):
        image = np.full((20, 20, 3), 30, np.uint8)
        self.assertEqual(prepare_gray(image, {"ocr_polarity": "light"})[0, 0], 225)
        self.assertEqual(prepare_gray(image, {"ocr_polarity": "dark"})[0, 0], 30)

    def test_brightness_slider_always_lightens_the_displayed_polarity(self):
        image = np.full((20, 20, 3), 30, np.uint8)
        for polarity in ("auto", "light", "dark"):
            original = prepare_gray(image, {"ocr_polarity": polarity})
            brighter = prepare_gray(image, {"ocr_polarity": polarity, "brightness": 20})
            self.assertGreater(brighter.mean(), original.mean())
        white = np.full((20, 20, 3), 250, np.uint8)
        self.assertTrue(np.all(prepare_gray(white, {"brightness": 100, "ocr_polarity": "dark"}) == 255))

    def test_classical_mask_locates_package_and_fills_letter_holes(self):
        image = np.full((200, 320, 3), 240, np.uint8)
        image[55:145, 60:260] = 30
        cv2.putText(image, "LM358", (85, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (240, 240, 240), 2)
        chip = classical_chip(image, {})
        self.assertIsNotNone(chip)
        self.assertGreater(chip.crop.shape[1], 180)
        self.assertLess(chip.crop.mean(), 80)
        self.assertEqual(chip.mask[100, 150], 255)

    def test_neural_refinement_cannot_escape_neural_mask(self):
        image = np.full((200, 320, 3), 30, np.uint8)
        mask = np.zeros((200, 320), np.uint8)
        mask[55:145, 60:260] = 255
        chip = classical_chip(image, {}, SimpleNamespace(mask=mask, confidence=0.9))
        self.assertIsNotNone(chip)
        self.assertFalse(np.any((chip.mask > 0) & (mask == 0)))

    def test_statistics_match_known_pixels(self):
        stats = image_statistics(np.uint8([[0, 10, 10, 20]]))
        self.assertEqual((stats["minimum"], stats["maximum"], stats["median"], stats["peak"]), (0, 20, 10, 10))

    def test_ocr_options_control_actual_tesseract_calls(self):
        data = dict(text=["LM358"], conf=[90], block_num=[1], par_num=[1], line_num=[1])
        settings = dict(auto_rotate=False, adaptive_threshold=True, uppercase_only=True, ocr_filter="median")
        with patch("microscope_ocr.ocr.shutil.which", return_value="tesseract"):
            with patch("pytesseract.image_to_data", return_value=data) as recognize:
                reading = recognize_text(np.full((100, 200, 3), 30, np.uint8), settings=settings)
        self.assertEqual(recognize.call_count, 8)
        self.assertTrue(all("tessedit_char_whitelist" in call.kwargs["config"] for call in recognize.call_args_list))
        self.assertEqual(reading.rotation, 0)
        self.assertEqual(reading.candidates, ["LM358"])


if __name__ == "__main__":
    unittest.main()
