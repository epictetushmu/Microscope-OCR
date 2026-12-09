"""Known resistor values and the actual box → review → overlay → library flow."""

import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QTimer, Qt
from PyQt6.QtTest import QTest

from microscope_ocr.app import MainWindow, create_application
from microscope_ocr.resistors import (
    COLOR_HEX, E96, decode_bands, decode_smd, format_resistance,
    make_resistor_scan, read_smd_marking, resistor_overlay, smd_text_crop, suggest_bands,
)
from microscope_ocr.resistor_tools import ResistorToolsDialog
from microscope_ocr.storage import ScanLibrary

APP = create_application([])


def wait_until(predicate, timeout=15):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        APP.processEvents()
        if predicate():
            return True
        sleep(.02)
    return False


def band_image(colors=("yellow", "violet", "red", "gold")):
    image = np.full((120, 480, 3), (145, 195, 220), np.uint8)
    for color, x in zip(colors, (80, 155, 230, 380)):
        value = COLOR_HEX[color].lstrip("#")
        image[:, x:x + 22] = tuple(int(value[i:i + 2], 16) for i in (4, 2, 0))
    return image


def resistor_photo():
    image = np.full((360, 760, 3), (65, 75, 65), np.uint8)
    image[120:240, 140:620] = band_image()
    return image, (140, 120, 620, 240)


class ResistorCalculationTests(unittest.TestCase):
    def test_three_four_five_and_six_band_reference_values(self):
        examples = [
            (("brown", "black", "red"), 1000, 20, None),
            (("yellow", "violet", "red", "gold"), 4700, 5, None),
            (("brown", "black", "black", "red", "brown"), 10000, 1, None),
            (("brown", "black", "black", "orange", "brown", "red"), 100000, 1, 50),
            (("green", "black", "silver", "gold"), .5, 5, None),
        ]
        for bands, ohms, tolerance, temp in examples:
            with self.subTest(bands=bands):
                value = decode_bands(bands)
                self.assertAlmostEqual(value.ohms, ohms)
                self.assertEqual(value.tolerance, tolerance)
                self.assertEqual(value.temp_coefficient, temp)

    def test_invalid_band_roles_are_rejected(self):
        for colors in (("gold", "red", "black", "brown"), ("black", "red", "red", "gold"),
                       ("brown", "black", "red", "white"), ("red", "green")):
            with self.subTest(colors=colors), self.assertRaises(ValueError):
                decode_bands(colors)

    def test_smd_digits_decimal_and_zero_jumper(self):
        for code, ohms in {"472": 4700, "1001": 1000, "220": 22, "4R7": 4.7,
                           "R100": .1, "R001": .001, "47R": 47, "0": 0, "000": 0}.items():
            with self.subTest(code=code):
                value = decode_smd(code)
                self.assertAlmostEqual(value.ohms, ohms)
                self.assertIsNone(value.tolerance)
        self.assertEqual(decode_smd(" 4r7 ").code, "4R7")

    def test_eia96_table_endpoints_and_non_formula_rounded_values(self):
        self.assertEqual(len(E96), 96)
        self.assertEqual(len(set(E96)), 96)
        for code, ohms in {"01C": 10000, "10C": 12400, "68X": 49.9, "96Y": 9.76, "96F": 97600000}.items():
            with self.subTest(code=code):
                self.assertAlmostEqual(decode_smd(code).ohms, ohms)

    def test_unknown_codes_and_forced_wrong_formats_do_not_get_values(self):
        for code in ("", "R", "12", "97C", "00A", "O1C", "LM358", "4K7", "12345"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                decode_smd(code)
        with self.assertRaises(ValueError):
            decode_smd("01C", "digits")

    def test_display_units_do_not_hide_small_or_large_values(self):
        for ohms, expected in ((0, "0 Ω"), (.001, "1 mΩ"), (.47, "470 mΩ"), (4.7, "4.7 Ω"),
                               (4700, "4.7 kΩ"), (1000000, "1 MΩ"), (1e9, "1 GΩ")):
            self.assertEqual(format_resistance(ohms), expected)


class ResistorImageTests(unittest.TestCase):
    def test_bands_are_located_and_decoded_horizontally_and_vertically(self):
        image = band_image()
        for pixels in (image, cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE), cv2.GaussianBlur(image, (3, 3), .6)):
            with self.subTest(shape=pixels.shape):
                suggestion = suggest_bands(pixels)
                self.assertEqual(suggestion.colors, ["yellow", "violet", "red", "gold"])
                self.assertEqual(decode_bands(suggestion.colors).ohms, 4700)
                self.assertEqual(len(suggestion.spans), 4)

    def test_reverse_direction_is_recognized_from_tolerance_band(self):
        suggestion = suggest_bands(cv2.flip(band_image(), 1))
        self.assertEqual(suggestion.colors, ["yellow", "violet", "red", "gold"])
        self.assertGreater(suggestion.spans[0][0], suggestion.spans[-1][0])

    def test_plain_body_does_not_invent_bands(self):
        suggestion = suggest_bands(np.full((100, 400, 3), 130, np.uint8))
        self.assertEqual(suggestion.colors, [])
        self.assertIn("expected 4", suggestion.message)

    def test_overlay_metadata_and_export_survive_library_reopen(self):
        image, roi = resistor_photo()
        source = image.copy()
        value = decode_bands(("yellow", "violet", "red", "gold"))
        result = make_resistor_scan(image, "resistor.png", roi, value, "THT", bands=value.code.split(" · "))
        np.testing.assert_array_equal(image, source)
        self.assertFalse(np.array_equal(result.annotated, source))
        np.testing.assert_array_equal(result.crop, image[120:240, 140:620])
        with TemporaryDirectory() as temporary:
            library = ScanLibrary(Path(temporary) / "library")
            record = library.save(result, {})
            reopened = ScanLibrary(library.root)
            data = reopened.details(record["id"])
            self.assertEqual(data["part"], "4.7 kΩ")
            self.assertEqual(data["segmentation"]["resistor"]["ohms"], 4700)
            self.assertTrue(data["segmentation"]["resistor"]["confirmed"])
            exported = reopened.export(record["id"], Path(temporary))
            self.assertEqual(json.loads((exported / "results.json").read_text())["segmentation"]["resistor"]["kind"], "THT")
            np.testing.assert_array_equal(cv2.imread(str(exported / "annotated.png")), result.annotated)
        with self.assertRaises(ValueError):
            resistor_overlay(image, (-1, 0, 50, 50), value, "THT")

    def test_numeric_ocr_codes_are_kept_and_cancellation_stops_before_tesseract(self):
        data = dict(text=["472"], conf=[85])
        with patch("microscope_ocr.resistors.shutil.which", return_value="tesseract"), \
             patch("pytesseract.image_to_data", return_value=data) as recognize:
            reading = read_smd_marking(band_image())
            self.assertEqual(reading.candidates, ["472"])
            self.assertEqual(decode_smd(reading.candidates[0]).ohms, 4700)
            self.assertEqual(recognize.call_count, 16)
            recognize.reset_mock()
            with self.assertRaises(InterruptedError):
                read_smd_marking(band_image(), cancelled=lambda: True)
            recognize.assert_not_called()

    @unittest.skipUnless(shutil.which("tesseract"), "Tesseract not installed")
    def test_real_tesseract_reads_a_short_numeric_resistor_marking(self):
        image = np.full((110, 260, 3), 30, np.uint8)
        cv2.putText(image, "472", (35, 83), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (245, 245, 245), 4, cv2.LINE_AA)
        reading = read_smd_marking(image)
        self.assertEqual(reading.candidates[0], "472", reading)

    @unittest.skipUnless(shutil.which("tesseract"), "Tesseract not installed")
    def test_smd_metal_contacts_are_excluded_from_real_ocr(self):
        from scripts.capture_resistors import example_image
        image, (x0, y0, x1, y1) = example_image("SMD")
        crop = image[y0:y1, x0:x1]
        surface, rotation = smd_text_crop(crop)
        self.assertLess(surface.shape[1], crop.shape[1])
        self.assertEqual(rotation, 0)
        self.assertEqual(read_smd_marking(crop).candidates[0], "472")
        vertical = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        surface_vertical, rotation = smd_text_crop(vertical)
        np.testing.assert_array_equal(surface_vertical, surface)
        self.assertEqual(rotation, 270)


class ResistorDesktopTests(unittest.TestCase):
    def test_edit_restores_confirmed_inputs_without_replacing_them_with_ocr(self):
        image, roi = resistor_photo()
        previous = dict(kind="SMD", bands=[], code="4R7", raw_ocr_text="4R7\n477", ocr_candidates=["4R7", "477"])
        with patch("microscope_ocr.resistor_tools.read_smd_marking") as recognize:
            dialog = ResistorToolsDialog(image, "resistor.png", roi, {}, previous=previous)
            dialog.show()
            try:
                self.assertTrue(wait_until(lambda: dialog.value is not None))
                self.assertEqual(dialog.value.ohms, 4.7)
                recognize.assert_not_called()
                dialog.code.setText("R100")
                dialog.confirm()
                self.assertEqual(dialog.result.metadata["resistor"]["ohms"], .1)
                self.assertEqual(dialog.result.metadata["resistor"]["raw_ocr_text"], "4R7\n477")
            finally:
                dialog.close()

    def test_closing_during_smd_ocr_waits_for_the_worker(self):
        image, roi = resistor_photo()
        release = Event()
        def held_read(*args, **kwargs):
            release.wait(5)
            raise InterruptedError()
        with patch("microscope_ocr.resistor_tools.read_smd_marking", side_effect=held_read):
            dialog = ResistorToolsDialog(image, "resistor.png", roi, {"resistor_kind": "SMD"})
            dialog.show()
            try:
                self.assertTrue(wait_until(lambda: dialog.ocr_running()))
                dialog.reject()
                self.assertTrue(dialog.worker.isInterruptionRequested())
                self.assertTrue(dialog.isVisible())
                release.set()
                self.assertTrue(wait_until(lambda: not dialog.isVisible() and not dialog.ocr_running()))
                self.assertIsNone(dialog.result)
            finally:
                release.set()
                self.assertTrue(wait_until(lambda: not dialog.ocr_running()))
                dialog.close()

    def test_dialog_previews_color_value_and_manual_smd_calculations(self):
        image, roi = resistor_photo()
        dialog = ResistorToolsDialog(image, "resistor.png", roi, {})
        dialog.show()
        try:
            self.assertTrue(wait_until(lambda: dialog.value is not None))
            self.assertEqual(dialog.value.ohms, 4700)
            self.assertIn("±5%", dialog.value_label.text())
            # Manual entry works even without Tesseract.
            with patch.object(dialog, "start_ocr"):
                dialog.kind.setCurrentIndex(1)
            dialog.code.setText("4R7")
            self.assertEqual(dialog.value.ohms, 4.7)
            dialog.code.setText("bad")
            self.assertIsNone(dialog.value)
            self.assertFalse(dialog.apply_button.isEnabled())
            dialog.code.setText("01C")
            self.assertEqual(dialog.value.ohms, 10000)
            dialog.confirm()
            self.assertEqual(dialog.result.metadata["resistor"]["kind"], "SMD")
        finally:
            dialog.close()

    def test_capture_in_resistor_mode_arms_box_without_starting_chip_detection(self):
        with TemporaryDirectory() as temporary:
            window = MainWindow(temporary)
            try:
                window.inspection_mode.setCurrentIndex(1)
                window.preferences["auto_analyze_capture"] = True
                window.latest_frame = resistor_photo()[0]
                with patch.object(window.worker, "submit") as submit:
                    window.capture_frame()
                    submit.assert_not_called()
                self.assertTrue(window.region_button.isChecked())
                self.assertTrue(window.inspection_view.selecting)
                self.assertFalse(window.detection_button.isEnabled())
                self.assertIn("THT", window.capture_hint.text())
            finally:
                window.close()
                self.assertTrue(wait_until(lambda: not window.worker.isRunning()))

    def test_drawing_box_opens_decoder_and_confirmation_saves_overlay(self):
        with TemporaryDirectory() as temporary:
            window = MainWindow(temporary)
            window.show()
            errors = []
            try:
                window.inspection_mode.setCurrentIndex(1)
                image, roi = resistor_photo()
                window.set_source(image, "resistor.png")
                APP.processEvents()
                def confirm_dialog():
                    dialog = window.resistor_dialog
                    if dialog is None:
                        QTimer.singleShot(20, confirm_dialog)
                        return
                    try:
                        dialog.detect_colors()
                        if dialog.value is None:
                            raise AssertionError(dialog.calculation.text())
                        dialog.confirm()
                    except Exception as error:
                        errors.append(str(error))
                        dialog.reject()
                QTimer.singleShot(100, confirm_dialog)
                view = window.inspection_view
                start = view.mapFromScene(QPointF(roi[0], roi[1]))
                end = view.mapFromScene(QPointF(roi[2], roi[3]))
                QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
                QTest.mouseMove(view.viewport(), end, delay=20)
                QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)
                self.assertTrue(wait_until(lambda: window.library.count() == 1 or bool(errors)))
                self.assertEqual(errors, [])
                self.assertEqual(window.part.text(), "4.7 kΩ")
                self.assertEqual(window.part_heading.text(), "RESISTANCE")
                self.assertTrue(window.part.isReadOnly())
                self.assertIn("THT resistor", window.result_status.text())
                self.assertFalse(window.search_datasheet_button.isEnabled())
                self.assertFalse(window.busy)
                self.assertIsNone(window.resistor_dialog)
                first_id = window.current_id
                window.notes.setPlainText("Board reference R12")
                window.save_changes()
                def edit_dialog():
                    dialog = window.resistor_dialog
                    if dialog is None:
                        QTimer.singleShot(20, edit_dialog)
                        return
                    try:
                        dialog.set_colors(["brown", "black", "red", "gold"])
                        dialog.confirm()
                    except Exception as error:
                        errors.append(str(error))
                        dialog.reject()
                QTimer.singleShot(100, edit_dialog)
                window.edit_resistor_button.click()
                self.assertEqual(errors, [])
                self.assertEqual(window.library.count(), 2)
                self.assertNotEqual(window.current_id, first_id)
                self.assertEqual(window.part.text(), "1 kΩ")
                self.assertEqual(window.notes.toPlainText(), "Board reference R12")
                self.assertEqual(window.library.details(first_id)["segmentation"]["resistor"]["ohms"], 4700)
                self.assertEqual(window.library.details(window.current_id)["segmentation"]["resistor"]["ohms"], 1000)
                self.assertEqual(window.history.currentItem().data(Qt.ItemDataRole.UserRole), window.current_id)
            finally:
                window.close()
                self.assertTrue(wait_until(lambda: not window.worker.isRunning()))


if __name__ == "__main__":
    unittest.main()
