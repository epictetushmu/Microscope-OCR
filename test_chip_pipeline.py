"""Geometry checks without model downloads, a camera, or a desktop."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from chip_pipeline import ChipDetector, largest_mask_rectangle, rank_chip_masks, refine_mask


class RectangleTests(unittest.TestCase):
    def test_matches_exhaustive_search(self):
        rng = np.random.default_rng(42)
        for _ in range(50):
            mask = rng.integers(0, 2, size=(4, 5), dtype=np.uint8)
            expected_area = 0
            for y0 in range(4):
                for y1 in range(y0 + 1, 5):
                    for x0 in range(5):
                        for x1 in range(x0 + 1, 6):
                            if mask[y0:y1, x0:x1].all():
                                expected_area = max(expected_area, (x1 - x0) * (y1 - y0))
            rectangle = largest_mask_rectangle(mask)
            if rectangle is None:
                self.assertEqual(expected_area, 0)
            else:
                x0, y0, x1, y1 = rectangle
                self.assertTrue(mask[y0:y1, x0:x1].all())
                self.assertEqual((x1 - x0) * (y1 - y0), expected_area)

    def test_empty_mask(self):
        self.assertIsNone(largest_mask_rectangle(np.zeros((10, 10), np.uint8)))
        image = np.zeros((10, 10, 3), np.uint8)
        self.assertIsNone(refine_mask(image, image[:, :, 0], "chip", 0.9))

    def test_rotated_chip_with_pins(self):
        # A known rectangular package with narrow protruding leads.
        mask = np.zeros((220, 320), np.uint8)
        cv2.rectangle(mask, (70, 70), (250, 150), 255, -1)
        for x in range(80, 250, 20):
            cv2.rectangle(mask, (x, 50), (x + 5, 170), 255, -1)
        for angle in (0, 27, 45, 80, 135):
            with self.subTest(angle=angle):
                rotation = cv2.getRotationMatrix2D((160, 110), angle, 1)
                rotated = cv2.warpAffine(mask, rotation, (320, 220), flags=cv2.INTER_NEAREST)
                image = cv2.cvtColor(rotated, cv2.COLOR_GRAY2BGR)
                chip = refine_mask(image, rotated, "chip", 0.9)
                self.assertIsNotNone(chip)
                h, w = chip.crop.shape[:2]
                self.assertGreater(w, h)
                self.assertGreater(w * h, 10000)
                self.assertGreater(np.mean(chip.crop), 250)

    def test_holes_are_filled_and_disconnected_noise_is_removed(self):
        mask = np.zeros((100, 180), np.uint8)
        mask[20:80, 20:160] = 255
        mask[40:45, 50:60] = 0
        mask[0:3, 0:3] = 255
        chip = refine_mask(np.zeros((100, 180, 3), np.uint8), mask, "chip", 0.9)
        self.assertIsNotNone(chip)
        self.assertEqual(chip.mask[42, 55], 255)
        self.assertEqual(chip.mask[1, 1], 0)

    def test_rejects_misaligned_mask(self):
        with self.assertRaises(ValueError):
            refine_mask(np.zeros((20, 20, 3), np.uint8), np.ones((10, 10)), "chip", 0.9)


class CandidateTests(unittest.TestCase):
    def test_large_photo_masks_are_bounded_and_restored_to_source_coordinates(self):
        image = np.full((1200, 1800, 3), 150, np.uint8)
        image[300:900, 450:1350] = 30
        mask = np.zeros((1, 400, 600), np.float32)
        mask[0, 100:300, 150:450] = 1
        data = Mock()
        data.cpu.return_value.numpy.return_value = mask
        box = SimpleNamespace(conf=SimpleNamespace(item=lambda: 0.9))
        model = Mock()
        model.predict.return_value = [SimpleNamespace(masks=SimpleNamespace(data=data), boxes=[box])]
        detector = object.__new__(ChipDetector)
        detector.model, detector.reference, detector.prompted = model, None, False
        detector.device, detector.image_size, detector.is_fastsam = "cpu", 600, True
        chips = detector.detect(image)
        inference = model.predict.call_args.args[0]
        self.assertEqual(inference.shape[:2], (400, 600))
        self.assertEqual(chips[0].mask.shape, (1200, 1800))
        self.assertGreater(chips[0].crop.shape[1], 850)
        self.assertGreater(chips[0].body_quad[:, 0].min(), 440)

    def test_prefers_package_over_board_and_letters(self):
        image = np.full((200, 300, 3), (30, 160, 30), np.uint8)
        image[50:150, 60:240] = 30
        masks = np.zeros((3, 200, 300), np.uint8)
        masks[0, 3:197, 3:297] = 1  # Near-full-frame board mask.
        masks[1, 50:150, 60:240] = 1
        masks[2, 80:85, 100:110] = 1  # Small lettering region.
        ranked = rank_chip_masks(image, masks)
        self.assertEqual([index for index, _ in ranked], [1])

    def test_uniform_white_background_has_no_candidate(self):
        image = np.full((100, 100, 3), 255, np.uint8)
        mask = np.zeros((1, 100, 100), np.uint8)
        mask[0, 20:80, 20:80] = 1
        self.assertEqual(rank_chip_masks(image, mask), [])


if __name__ == "__main__":
    unittest.main()
