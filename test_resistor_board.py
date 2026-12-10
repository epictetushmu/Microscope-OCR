"""Rotated crop geometry, multiple resistor state, pointer tools, and persistence."""

import csv
import math
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QMessageBox

from microscope_ocr.app import MainWindow
from microscope_ocr.ocr import OCRReading
from microscope_ocr.resistor_board import BoardResistor, RotatedRegion, make_board_scan
from microscope_ocr.inspection_workspace import InspectionWorkspace
from microscope_ocr.resistors import read_smd_marking, suggest_bands
from microscope_ocr.storage import ScanLibrary
from microscope_ocr.widgets import DEFAULT_SETTINGS
from test_resistors import APP, band_image, wait_until
from test_datasheets import PDF


def rotated_example(kind="THT", angle=28):
    from scripts.capture_resistors import example_image
    original, (x0, y0, x1, y1) = example_image(kind)
    body = original[y0:y1, x0:x1]
    region = RotatedRegion(550, 330, body.shape[1], body.shape[0], angle)
    board = np.full((700, 1100, 3), (60, 75, 65), np.uint8)
    transform = cv2.getPerspectiveTransform(np.float32([[0, 0], [body.shape[1], 0],
        [body.shape[1], body.shape[0]], [0, body.shape[0]]]), region.corners().astype(np.float32))
    warped = cv2.warpPerspective(body, transform, (1100, 700), flags=cv2.INTER_CUBIC)
    mask = np.zeros(board.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(region.corners()).astype(np.int32), 255)
    board[mask > 0] = warped[mask > 0]
    return board, region, body


def confirmed(ref, kind, region):
    item = BoardResistor(ref, kind, region)
    if kind == "THT":
        item.bands = ["yellow", "violet", "red", "gold"]
    else:
        item.code = "472"
    item.calculate()
    item.confirmed = True
    return item


class RotatedRegionTests(unittest.TestCase):
    def test_axis_aligned_crop_matches_array_slice_exactly(self):
        image = np.random.default_rng(42).integers(0, 255, (260, 440, 3), dtype=np.uint8)
        region = RotatedRegion.from_roi((60, 90, 370, 160))
        np.testing.assert_array_equal(region.crop(image), image[90:160, 60:370])
        self.assertEqual(RotatedRegion.from_metadata(region.metadata()), region)

    def test_rotated_crop_recovers_the_body_and_band_order(self):
        for angle in (-40, 28, 90):
            with self.subTest(angle=angle):
                image, region, body = rotated_example(angle=angle)
                crop = region.crop(image)
                self.assertEqual(crop.shape, body.shape)
                self.assertLess(np.abs(crop[5:-5].astype(float) - body[5:-5].astype(float)).mean(), 4)
                self.assertEqual(suggest_bands(crop).colors, ["yellow", "violet", "red", "gold"])

    def test_finite_coordinates_and_complete_bounds_are_required(self):
        for args in ((10, 10, 7, 20, 0), (float("nan"), 10, 20, 20, 0), (10, 10, 20, 20, float("inf"))):
            with self.assertRaises(ValueError):
                RotatedRegion(*args)
        image = np.zeros((200, 300, 3), np.uint8)
        outside = RotatedRegion(40, 20, 80, 20, 45)
        self.assertFalse(outside.inside(image))
        with self.assertRaises(ValueError):
            outside.crop(image)

    def test_smd_ocr_reads_the_actual_rotated_selection(self):
        import shutil
        if not shutil.which("tesseract"):
            self.skipTest("Tesseract not installed")
        image, region, _ = rotated_example("SMD", 32)
        self.assertEqual(read_smd_marking(region.crop(image)).candidates[0], "472")


class ResistorBoardStorageTests(unittest.TestCase):
    def test_all_boxes_values_angles_and_crop_artifacts_round_trip(self):
        image = np.full((700, 1100, 3), 80, np.uint8)
        entries = [confirmed("R1", "THT", RotatedRegion(300, 240, 300, 80, 25)),
                   confirmed("R2", "SMD", RotatedRegion(800, 460, 200, 100, -35))]
        result = make_board_scan(image, "board.jpg", entries, "Power board", "R12 / R18 checked")
        with TemporaryDirectory() as temporary:
            library = ScanLibrary(Path(temporary) / "library")
            record = library.save(result, {})
            restored_library = ScanLibrary(library.root)
            details = restored_library.details(record["id"])
            self.assertEqual(details["notes"], "R12 / R18 checked")
            self.assertEqual(details["part"], "Power board")
            data = details["segmentation"]["resistors"]
            self.assertEqual([entry["kind"] for entry in data], ["THT", "SMD"])
            self.assertEqual([entry["region"]["angle"] for entry in data], [25, -35])
            restored = [BoardResistor.restore(image, entry, library.directory(record["id"])) for entry in data]
            self.assertTrue(all(entry.confirmed for entry in restored))
            self.assertEqual([entry.value.ohms for entry in restored], [4700, 4700])
            exported = restored_library.export(record["id"], Path(temporary))
            for entry in restored:
                path = exported / f"resistors/{entry.ref}-crop.png"
                np.testing.assert_array_equal(cv2.imread(str(path)), entry.region.crop(image))
                self.assertTrue((exported / f"resistors/{entry.ref}-ocr.png").is_file())
            self.assertTrue((exported / "annotated.png").is_file())

    def test_unconfirmed_values_and_escaping_artifact_names_cannot_save(self):
        image = np.zeros((250, 400, 3), np.uint8)
        item = confirmed("R1", "SMD", RotatedRegion(200, 125, 200, 60))
        item.confirmed = False
        with self.assertRaises(ValueError):
            make_board_scan(image, "board", [item])
        item.confirmed = True
        result = make_board_scan(image, "board", [item])
        result.artifacts["../outside.png"] = image
        with TemporaryDirectory() as temporary:
            library = ScanLibrary(Path(temporary) / "library")
            with self.assertRaises(ValueError):
                library.save(result, {})
            self.assertEqual(library.count(), 0)
            self.assertEqual(list(library.scans.iterdir()), [])
            self.assertFalse((library.root / "outside.png").exists())


class ResistorCanvasTests(unittest.TestCase):
    def setUp(self):
        self.tools = InspectionWorkspace({**DEFAULT_SETTINGS, "component_kind": "THT"})
        self.tools.resize(1250, 850)
        self.tools.show()
        self.tools.load_image(np.full((700, 1100, 3), 110, np.uint8), "board")
        APP.processEvents()

    def tearDown(self):
        self.tools.close()
        self.tools.inspector.deleteLater()

    def drag(self, start, end):
        view = self.tools.canvas
        start = view.mapFromScene(QPointF(*start))
        end = view.mapFromScene(QPointF(*end))
        QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(view.viewport(), end, delay=20)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)
        APP.processEvents()

    def test_pointer_can_create_select_move_rotate_and_resize_multiple_boxes(self):
        tools = self.tools
        tools.begin_add()
        self.drag((200, 220), (520, 310))
        self.assertEqual(len(tools.entries), 1)
        item = tools.current()
        self.assertAlmostEqual(item.region.width, 320, delta=3)
        tools.new_kind = "SMD"
        tools.begin_add()
        self.drag((650, 400), (850, 480))
        self.assertEqual([entry.kind for entry in tools.entries], ["THT", "SMD"])
        self.assertEqual(tools.active_id, "R2")
        tools.code.setText("4R7")
        tools.confirm_selected()
        tools.select("R1")
        old = tools.current().region
        start = tools.canvas.rotation_point(old)
        radians = math.radians(30)
        rotation = np.array([[math.cos(radians), -math.sin(radians)], [math.sin(radians), math.cos(radians)]])
        end = (start - (old.cx, old.cy)) @ rotation.T + (old.cx, old.cy)
        self.drag(start, end)
        rotated = tools.current().region
        self.assertAlmostEqual(rotated.angle, 30, delta=2)
        self.assertAlmostEqual(tools.angle.value(), rotated.angle, delta=.2)
        self.assertTrue(tools.entries[1].confirmed)
        self.assertEqual(tools.entries[1].value.ohms, 4.7)
        self.drag((rotated.cx, rotated.cy), (rotated.cx + 45, rotated.cy + 30))
        moved = tools.current().region
        self.assertAlmostEqual(moved.cx, rotated.cx + 45, delta=3)
        self.assertAlmostEqual(moved.cy, rotated.cy + 30, delta=3)
        corner = moved.corners()[2]
        change = np.array([25, 20]) @ rotation.T
        self.drag(corner, corner + change)
        resized = tools.current().region
        self.assertGreater(resized.width, moved.width + 20)
        self.assertGreater(resized.height, moved.height + 15)
        np.testing.assert_allclose(resized.corners()[0], moved.corners()[0], atol=2)

    def test_box_rotation_invalidates_only_that_resistor_and_rejects_outside_image(self):
        tools = self.tools
        tools.new_kind = "SMD"
        tools.add_region(RotatedRegion(300, 250, 200, 60))
        tools.code.setText("472")
        tools.confirm_selected()
        tools.angle.setValue(25)
        self.assertFalse(tools.current().confirmed)
        self.assertEqual(tools.current().code, "")
        self.assertIsNone(tools.current().value)
        tools.add_region(RotatedRegion(160, 40, 300, 60))
        messages = []
        tools.message.connect(messages.append)
        tools.angle.setValue(45)
        self.assertEqual(tools.current().region.angle, 0)
        self.assertIn("inside", messages[-1])

    def test_values_and_types_stay_with_each_box_when_switching_selection(self):
        tools = self.tools
        tools.new_kind = "SMD"
        tools.add_region(RotatedRegion(300, 200, 240, 80))
        tools.code.setText("4R7")
        tools.confirm_selected()
        tools.new_kind = "THT"
        tools.add_region(RotatedRegion(750, 400, 240, 80, -20))
        for combo, color in zip(tools.bands, ["brown", "black", "red", "gold"]):
            combo.setCurrentIndex(combo.findData(color))
        tools.confirm_selected()
        self.assertEqual([entry.value.ohms for entry in tools.entries], [4.7, 1000])
        tools.select("R1")
        self.assertEqual(tools.kind.currentData(), "SMD")
        self.assertEqual(tools.code.text(), "4R7")
        self.assertEqual(tools.angle.value(), 0)
        tools.remove_selected()
        self.assertEqual(tools.active_id, "R2")
        self.assertEqual(tools.current().value.ohms, 1000)
        tools.add_region(RotatedRegion(300, 200, 240, 80))
        self.assertEqual(tools.active_id, "R3")

    def test_revised_geometry_rejects_an_earlier_reading(self):
        tools = self.tools
        entry = tools.add_region(RotatedRegion(300, 200, 240, 80), "SMD")
        request = tools.requests([entry])[0]
        tools.angle.setValue(25)
        tools.apply_reading(request, OCRReading("472", 90, 0, "Test", np.zeros((40, 100), np.uint8), ["472"]))
        self.assertIsNone(tools.current().reading)
        self.assertEqual(tools.current().code, "")


class BoardMainWindowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.window = MainWindow(self.temporary.name)
        self.window.resize(1366, 768)
        self.window.show()
        self.tools = self.window.workspace

    def tearDown(self):
        self.tools.dirty = False
        self.window.close()
        self.assertTrue(wait_until(lambda: not self.window.worker.isRunning() and not self.window.isVisible()))
        self.temporary.cleanup()

    def test_real_workbench_save_reopen_export_with_unread_part_and_pdf(self):
        from scripts.capture_resistor_board import example_board

        window, tools = self.window, self.tools
        image, selections = example_board()
        window.set_source(image, "mixed.png")
        chip = tools.add_region(RotatedRegion(825, 130, 270, 95, 10), "IC")
        for kind, region in selections:
            tools.add_region(region, kind)
        tools.select("R3")
        tools.mark_unread()
        self.assertIsNotNone(window.save_current())
        release = Event()

        def chip_read(*args, **kwargs):
            release.wait(5)
            return OCRReading("LM358", 90, 0, "Test", np.zeros((40, 100), np.uint8), ["LM358"])

        smd_read = OCRReading("472", 92, 0, "Test", np.zeros((40, 100), np.uint8), ["472"])
        with patch("microscope_ocr.ocr.recognize_text", side_effect=chip_read), \
             patch("microscope_ocr.workers.read_smd_marking", return_value=smd_read):
            window.read_pending()
            tools.select("R2")
            release.set()
            self.assertTrue(wait_until(lambda: not window.busy))
        self.assertEqual(chip.part, "LM358")
        self.assertEqual(tools.active_id, "R2")
        self.assertEqual(tools.current().value.ohms, 4700)
        for ref in ("U1", "R1", "R2"):
            tools.select(ref)
            tools.confirm_selected()
        tools.select("R3")
        tools.mark_unread()
        tools.notes = "Verify R3 on the bench"
        record = window.save_current()
        self.assertIsNotNone(record)
        self.assertEqual(window.library.get(record)["method"], "Inspection draft")
        pdf = window.library.root / "datasheets" / "LM358.pdf"
        pdf.parent.mkdir()
        pdf.write_bytes(PDF)
        window.library.attach_datasheet(record, "LM358", pdf, "https://vendor.example/LM358.pdf", component="U1")
        self.assertIsNone(window.library.datasheet(record, "LM358", component="R1"))
        window.set_source(image, "different frame")
        window.show_scan(record)
        self.assertEqual([item.status for item in tools.entries], ["Confirmed", "Confirmed", "Confirmed", "Unread"])
        self.assertEqual([item.region.angle for item in tools.entries], [10, -22, 28, 10])
        self.assertEqual(tools.notes, "Verify R3 on the bench")
        tools.notes = "Check connector too"
        tools.mark_dirty()
        revised = window.save_current()
        self.assertNotEqual(record, revised)
        self.assertIsNotNone(window.library.datasheet(revised, "LM358", component="U1"))
        exported = window.library.export(revised, Path(self.temporary.name))
        with (exported / "components.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = {row["reference"]: row for row in csv.DictReader(stream)}
        self.assertEqual(rows["U1"]["pdf"], "datasheets/LM358.pdf")
        self.assertEqual(rows["R1"]["ohms"], "4700.0")
        self.assertEqual(rows["R3"]["status"], "Unread")
        self.assertEqual(rows["R3"]["ohms"], "")
        self.assertEqual(len(rows), 4)
        self.assertTrue(all((exported / row["crop"]).is_file() for row in rows.values()))

    def test_unfinished_capture_can_save_or_cancel_before_replacing_a_frame(self):
        window, tools = self.window, self.tools
        image = np.full((400, 700, 3), 110, np.uint8)
        window.set_source(image, "original")
        tools.add_region(RotatedRegion(300, 200, 240, 80), "THT")
        window.latest_frame = np.zeros_like(image)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel):
            self.assertFalse(window.capture_frame())
        self.assertEqual(tools.source, "original")
        self.assertTrue(tools.dirty)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Save):
            self.assertTrue(window.capture_frame(run_auto=False))
        self.assertEqual(window.library.count(), 1)
        self.assertEqual(window.library.list()[0]["method"], "Inspection draft")
        self.assertEqual(tools.entries, [])

    def test_legacy_single_and_board_resistor_records_reopen_in_the_same_canvas(self):
        from test_resistors import resistor_photo
        from microscope_ocr.resistors import make_resistor_scan, decode_bands
        image, roi = resistor_photo()
        value = decode_bands(["yellow", "violet", "red", "gold"])
        single = make_resistor_scan(image, "older single resistor", roi, value, "THT", bands=value.code.split(" · "))
        first = self.window.library.save(single, {})["id"]
        self.window.show_scan(first)
        self.assertTrue(self.tools.current().confirmed)
        self.assertEqual(self.tools.current().value.ohms, 4700)
        self.window.begin_add_kind("SMD")
        self.assertTrue(self.tools.canvas.adding)
        old_group = make_board_scan(image, "older resistor board", [confirmed("R1", "THT", RotatedRegion.from_roi(roi))])
        second = self.window.library.save(old_group, {})["id"]
        self.window.show_scan(second)
        self.assertEqual(len(self.tools.entries), 1)
        self.assertEqual(self.tools.current().value.ohms, 4700)

    def test_crop_and_confirm_are_visible_with_six_band_controls_at_laptop_size(self):
        image = np.full((440, 700, 3), 110, np.uint8)
        self.window.set_source(image, "layout")
        self.tools.add_region(RotatedRegion(240, 200, 240, 80), "THT")
        self.tools.band_count.setCurrentIndex(self.tools.band_count.findData(6))
        APP.processEvents()
        for widget in (self.tools.confirm_button, self.tools.previews):
            top_left = widget.mapTo(self.window, widget.rect().topLeft())
            bottom_right = widget.mapTo(self.window, widget.rect().bottomRight())
            self.assertTrue(widget.isVisible())
            self.assertTrue(self.window.rect().contains(top_left))
            self.assertTrue(self.window.rect().contains(bottom_right))


if __name__ == "__main__":
    unittest.main()
