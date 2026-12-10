"""Persistence, scan lifecycle, and desktop interaction regression checks.

Run with: QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest -v test_desktop
"""

import csv
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from microscope_ocr.app import MainWindow, create_application
from microscope_ocr.engine import ScanEngine, ScanResult, DetectionPreview, ChipNotFoundError
from microscope_ocr.ocr import OCRReading, part_candidates, recognize_text
from microscope_ocr.storage import ScanLibrary
from microscope_ocr.resistor_board import RotatedRegion
from microscope_ocr.workers import CameraWorker
from microscope_ocr.datasheets import DatasheetResult, search_url
from microscope_ocr.image_tools import ImageToolsDialog
from microscope_ocr.widgets import SettingsDialog
from test_datasheets import PDF

APP = create_application([])


def wait_until(predicate, timeout=15):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        APP.processEvents()
        if predicate():
            return True
        sleep(0.02)
    return False


def sample_result():
    image = np.full((90, 180, 3), 30, np.uint8)
    reading = OCRReading("SN74LS08N\nRQ8545A", 87.5, 0, "Grayscale", image[:, :, 0], ["SN74LS08N"])
    return ScanResult(image, image.copy(), image.copy(), reading, "sample.jpg", "Selected region", 1.2)


def sample_detection(found=True):
    image = sample_result().original
    annotated = image.copy()
    mask = np.zeros(image.shape[:2], np.uint8) if found else None
    if found:
        mask[20:70, 20:160] = 255
        cv2.rectangle(annotated, (20, 20), (159, 69), (0, 0, 255), 3)
    return DetectionPreview(image, annotated, image[20:70, 20:160].copy() if found else image.copy(),
                            "sample.jpg", "Automatic chip crop" if found else "Full image · no chip boundary found",
                            0.1, mask, {}, True)


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.library = ScanLibrary(self.root / "library")

    def tearDown(self):
        self.temporary.cleanup()

    def test_rescans_have_unique_ids_and_preserve_originals(self):
        first = self.library.save(sample_result(), {})
        second = self.library.save(sample_result(), {})
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(self.library.count(), 2)
        stored = cv2.imread(str(self.library.directory(first["id"]) / "original.png"))
        np.testing.assert_array_equal(stored, sample_result().original)

    def test_corrections_survive_reopen_and_exports(self):
        record = self.library.save(sample_result(), {})
        self.library.update(record["id"], part="SN74LS08N", text="Corrected marking", notes="Board U12 · checked")
        reopened = ScanLibrary(self.library.root)
        self.assertEqual(reopened.list("U12")[0]["id"], record["id"])
        self.assertEqual(reopened.details(record["id"])["raw_text"], "SN74LS08N\nRQ8545A")
        self.assertEqual(reopened.details(record["id"])["text"], "Corrected marking")
        (self.root / "export").mkdir()
        exported = reopened.export(record["id"], self.root / "export")
        self.assertEqual(json.loads((exported / "results.json").read_text())["notes"], "Board U12 · checked")
        self.assertTrue((exported / "original.png").exists())
        second_export = reopened.export(record["id"], self.root / "export")
        self.assertNotEqual(exported, second_export)
        reopened.export_csv(self.root / "library.csv")
        with (self.root / "library.csv").open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual(next(csv.DictReader(stream))["text"], "Corrected marking")

    def test_failed_image_write_leaves_no_partial_scan(self):
        with patch("microscope_ocr.storage.cv2.imwrite", return_value=False):
            with self.assertRaises(OSError):
                self.library.save(sample_result(), {})
        self.assertEqual(self.library.count(), 0)
        self.assertEqual(list(self.library.scans.iterdir()), [])

    def test_scan_paths_reject_traversal(self):
        with self.assertRaises(ValueError):
            self.library.directory("../other")

    def test_datasheet_attachment_survives_reopen_and_is_exported(self):
        record = self.library.save(sample_result(), {})
        directory = self.library.root / "datasheets"
        directory.mkdir()
        pdf = directory / "LM358.pdf"
        pdf.write_bytes(PDF)
        self.library.attach_datasheet(record["id"], "LM358", pdf, "https://vendor.example/LM358.pdf")
        reopened = ScanLibrary(self.library.root)
        self.assertEqual(reopened.datasheet(record["id"], "lm358")["path"], pdf)
        exported = reopened.export(record["id"], self.root)
        self.assertEqual((exported / "datasheets/LM358.pdf").read_bytes(), PDF)
        metadata = json.loads((exported / "results.json").read_text())
        self.assertEqual(metadata["datasheets"][0]["file"], "datasheets/LM358.pdf")
        self.assertTrue(metadata["datasheets"][0]["available"])

    def test_missing_pdf_does_not_break_export_or_reopen(self):
        record = self.library.save(sample_result(), {})
        directory = self.library.root / "datasheets"
        directory.mkdir()
        pdf = directory / "LM358.pdf"
        pdf.write_bytes(PDF)
        self.library.attach_datasheet(record["id"], "LM358", pdf, "https://vendor.example/LM358.pdf")
        pdf.unlink()
        self.assertIsNone(self.library.datasheet(record["id"], "LM358"))
        exported = self.library.export(record["id"], self.root)
        self.assertFalse(json.loads((exported / "results.json").read_text())["datasheets"][0]["available"])


class EngineTests(unittest.TestCase):
    def test_preview_is_published_before_ocr_is_called(self):
        order = []
        def read(*args, **kwargs):
            self.assertEqual(order, ["box"])
            order.append("ocr")
            return sample_result().reading
        with patch.object(ScanEngine, "locate", return_value=sample_detection()):
            with patch("microscope_ocr.engine.recognize_text", side_effect=read):
                ScanEngine().analyze(sample_result().original, "source", {},
                                     on_detection=lambda preview: order.append("box"), stop_without_box=True)
        self.assertEqual(order, ["box", "ocr"])

    def test_app_can_stop_on_missing_box_before_ocr(self):
        previews = []
        with patch.object(ScanEngine, "locate", return_value=sample_detection(False)):
            with patch("microscope_ocr.engine.recognize_text") as ocr:
                with self.assertRaises(ChipNotFoundError):
                    ScanEngine().analyze(sample_result().original, "source", {},
                                         on_detection=previews.append, stop_without_box=True)
        self.assertEqual(len(previews), 1)
        ocr.assert_not_called()

    def test_detection_off_still_allows_full_frame_ocr(self):
        with patch("microscope_ocr.engine.ChipDetector") as detector:
            with patch("microscope_ocr.engine.recognize_text", return_value=sample_result().reading) as ocr:
                result = ScanEngine().analyze(sample_result().original, "source", {"auto_crop": False}, stop_without_box=True)
        detector.assert_not_called()
        ocr.assert_called_once()
        self.assertEqual(result.method, "Full image")

    def test_manual_region_bypasses_model_and_keeps_source(self):
        image = np.arange(60 * 80 * 3, dtype=np.uint8).reshape((60, 80, 3))
        original = image.copy()
        with patch("microscope_ocr.engine.ChipDetector") as detector:
            with patch("microscope_ocr.engine.recognize_text", return_value=sample_result().reading):
                result = ScanEngine().analyze(image, "source", {}, (10, 15, 50, 40))
        detector.assert_not_called()
        np.testing.assert_array_equal(result.crop, image[15:40, 10:50])
        np.testing.assert_array_equal(image, original)
        self.assertEqual(result.method, "Selected region")

    def test_no_boundary_uses_explicit_full_image_ocr(self):
        image = sample_result().original
        with patch("microscope_ocr.engine.ChipDetector") as detector:
            detector.return_value.detect.return_value = []
            with patch("microscope_ocr.engine.recognize_text", return_value=sample_result().reading):
                result = ScanEngine().analyze(image, "source", {})
        self.assertIn("no chip boundary", result.method)
        self.assertIsNone(result.mask)
        np.testing.assert_array_equal(result.crop, image)

    def test_cancel_before_processing_does_not_run_ocr(self):
        with patch("microscope_ocr.engine.recognize_text") as ocr:
            with self.assertRaises(InterruptedError):
                ScanEngine().analyze(sample_result().original, "source", {}, cancelled=lambda: True)
        ocr.assert_not_called()

    def test_part_suggestions_require_letters_and_digits(self):
        self.assertEqual(part_candidates("SN74LS08N 2026 LOGO SN74LS08N DG212CJ"), ["SN74LS08N", "DG212CJ"])

    def test_exact_agreement_prioritizes_a_marking_from_the_actual_ocr_passes(self):
        codes = ["SN74LS08N", "SN74LS08N", "SN74LSO8N", "SN74LSO8N", "SN74LSO08N", "SN74LS08N"]
        rows = [dict(text=[code], conf=[98 if index == 4 else 32], block_num=[1], par_num=[1], line_num=[1])
                for index, code in enumerate(codes)]
        with patch("microscope_ocr.ocr.shutil.which", return_value="tesseract"), \
             patch("pytesseract.image_to_data", side_effect=rows):
            output = recognize_text(sample_result().crop, settings={"auto_rotate": False})
        self.assertEqual(output.candidates[0], "SN74LS08N")
        self.assertEqual(output.text, "SN74LSO08N")


class DesktopTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.window = MainWindow(self.temporary.name)
        self.window.resize(1366, 768)
        self.window.show()
        self.tools = self.window.workspace
        self.errors = []
        self.window.problem = self.errors.append
        APP.processEvents()

    def tearDown(self):
        self.tools.dirty = False
        self.window.close()
        self.assertTrue(wait_until(lambda: not self.window.isVisible()))
        self.assertTrue(wait_until(lambda: not self.window.worker.isRunning()))
        self.temporary.cleanup()

    def set_frame(self):
        self.window.set_source(sample_result().original, "sample.jpg")
        return self.tools.add_region(RotatedRegion.from_roi((20, 20, 159, 69)), "IC")

    def ready_pdf(self, part="LM358"):
        self.set_frame()
        self.tools.part.setText(part)
        self.tools.confirm_selected()

    def test_typing_preserves_space_and_r_and_saved_marking(self):
        self.set_frame()
        self.tools.marking.setFocus()
        QTest.keyClicks(self.tools.marking, "repair resistor")
        self.assertEqual(self.tools.marking.toPlainText(), "repair resistor")
        self.assertFalse(self.tools.canvas.adding)
        record = self.window.save_current()
        self.assertEqual(self.window.library.details(record)["segmentation"]["components"][0]["marking"], "repair resistor")

    def test_manual_capture_reads_the_exact_preview_without_detecting_twice(self):
        self.window.latest_frame = sample_result().original
        self.window.update_actions()
        detection = sample_detection()
        with patch("microscope_ocr.workers.ScanEngine.locate", return_value=detection) as locate, \
             patch("microscope_ocr.ocr.recognize_text", return_value=sample_result().reading) as ocr:
            self.window.capture_action.trigger()
            self.assertTrue(wait_until(lambda: not self.window.busy))
            self.assertEqual(self.tools.current().ref, "U1")
            self.assertIsNotNone(self.tools.crop_view.item)
            self.assertIn("Chip box ready", self.window.statusBar().currentMessage())
            self.assertEqual(self.window.library.count(), 0)
            ocr.assert_not_called()
            self.window.read_action.trigger()
            self.assertTrue(wait_until(lambda: not self.window.busy))
        locate.assert_called_once()
        ocr.assert_called_once()
        self.assertIs(ocr.call_args.args[0], detection.crop)
        self.assertEqual(self.tools.current().part, "SN74LS08N")
        self.assertEqual(self.tools.current().status, "Review")
        scan_id = self.window.save_current()
        directory = self.window.library.directory(scan_id)
        self.assertTrue((directory / "components/U1-mask.png").is_file())
        self.window.set_source(sample_result().original, "different")
        self.window.show_scan(scan_id)
        np.testing.assert_array_equal(self.tools.current().detection_mask, detection.mask)
        np.testing.assert_array_equal(self.tools.current().crop(self.tools.image), detection.crop)

    def test_capture_auto_saves_a_draft_while_detection_off_bypasses_the_model(self):
        self.window.latest_frame = sample_result().original
        self.window.update_actions()
        self.window.detection_button.click()
        self.window.capture_auto_button.click()
        with patch("microscope_ocr.workers.ScanEngine.locate") as locate, \
             patch("microscope_ocr.ocr.recognize_text", return_value=sample_result().reading):
            self.window.capture_frame()
            self.assertTrue(wait_until(lambda: not self.window.busy))
        locate.assert_not_called()
        details = self.window.library.details(self.window.current_id)
        self.assertEqual(details["method"], "Inspection draft")
        self.assertTrue(details["settings"]["auto_analyze_capture"])
        self.assertFalse(details["settings"]["auto_crop"])

    def test_auto_capture_shows_box_before_text_and_draft(self):
        from threading import Event
        release = Event()
        self.window.save_preferences({"auto_analyze_capture": True})
        self.window.latest_frame = sample_result().original
        with patch("microscope_ocr.workers.ScanEngine.locate", return_value=sample_detection()), \
             patch("microscope_ocr.ocr.recognize_text", side_effect=lambda *a, **k: (release.wait(5), sample_result().reading)[1]):
            try:
                self.window.capture_frame()
                self.assertTrue(wait_until(lambda: self.window.job == "read"))
                self.assertEqual(self.tools.current().ref, "U1")
                self.assertIsNotNone(self.tools.crop_view.item)
                self.assertEqual(self.window.library.count(), 0)
            finally:
                release.set()
            self.assertTrue(wait_until(lambda: not self.window.busy))
        self.assertEqual(self.window.library.count(), 1)

    def test_missing_chip_pauses_auto_capture_with_help(self):
        self.window.save_preferences({"auto_analyze_capture": True})
        self.window.latest_frame = sample_result().original
        with patch("microscope_ocr.workers.ScanEngine.locate", return_value=sample_detection(False)), \
             patch("microscope_ocr.ocr.recognize_text") as ocr:
            self.window.capture_frame()
            self.assertTrue(wait_until(lambda: not self.window.busy))
        ocr.assert_not_called()
        self.assertIn("No chip found", self.window.statusBar().currentMessage())
        self.assertEqual(self.window.library.count(), 0)
        self.assertEqual(self.errors, [])

    def test_read_failure_leaves_the_box_and_app_usable(self):
        self.set_frame()
        with patch("microscope_ocr.ocr.recognize_text", side_effect=RuntimeError("test missing OCR engine")):
            self.window.analyze()
            self.assertTrue(wait_until(lambda: not self.window.busy))
        self.assertTrue(self.window.open_action.isEnabled())
        self.assertIn("test missing OCR engine", self.window.statusBar().currentMessage())
        self.assertEqual(len(self.tools.entries), 1)
        self.assertTrue(self.window.save_current())

    def test_batch_continues_after_failure_and_reports_totals(self):
        from chip_pipeline import ROOT
        with patch("microscope_ocr.workers.ScanEngine.analyze", side_effect=[RuntimeError("bad frame"), sample_result()]):
            self.window.start_batch([ROOT / "images/img2.jpg", ROOT / "images/img4.jpg"])
            self.assertTrue(wait_until(lambda: not self.window.busy))
        self.assertEqual(self.window.library.count(), 1)
        self.assertIn("1 skipped", self.window.statusBar().currentMessage())
        self.assertEqual(self.errors, [])

    def test_datasheet_follows_the_requested_component_across_selection_changes(self):
        from threading import Event
        release = Event()
        self.ready_pdf()
        self.tools.add_region(RotatedRegion.from_roi((50, 20, 120, 70)), "IC")
        self.tools.part.setText("NE555")
        self.tools.confirm_selected()
        self.tools.select("U1")
        directory = self.window.library.root / "datasheets"
        directory.mkdir()
        pdf = directory / "LM358.pdf"
        pdf.write_bytes(PDF)
        result = DatasheetResult("LM358", pdf, "https://vendor.example/LM358.pdf", search_url("LM358"))

        def download(*args, **kwargs):
            release.wait(5)
            return result

        with patch("microscope_ocr.workers.lookup_datasheet", side_effect=download) as lookup, \
             patch("microscope_ocr.app.QDesktopServices.openUrl", return_value=True) as opened:
            try:
                self.window.search_datasheet()
                self.tools.select("U2")
            finally:
                release.set()
            self.assertTrue(wait_until(lambda: opened.called and not self.window.datasheet_worker.isRunning()))
            record_id = self.window.current_id
            self.assertTrue(opened.call_args.args[0].isLocalFile())
            self.assertIsNotNone(self.window.library.datasheet(record_id, "LM358", component="U1"))
            self.assertIsNone(self.window.library.datasheet(record_id, "LM358", component="U2"))
            self.assertEqual(self.tools.active_id, "U2")
            self.tools.select("U1")
            self.window.search_datasheet()
            self.assertEqual(lookup.call_count, 1)
            self.tools.part.setText("NE5532")
            self.assertFalse(self.tools.pdf_button.isEnabled())

    def test_no_pdf_opens_the_matching_alldatasheet_page(self):
        self.ready_pdf()
        page = "https://www.alldatasheet.com/datasheet-pdf/view/example/TI/LM358.html"
        result = DatasheetResult("LM358", None, "", page, message="Open matching datasheet")
        with patch("microscope_ocr.workers.lookup_datasheet", return_value=result), \
             patch("microscope_ocr.app.QDesktopServices.openUrl", return_value=True) as opened:
            self.window.search_datasheet()
            self.assertTrue(wait_until(lambda: opened.called and not self.window.datasheet_worker.isRunning()))
            self.assertEqual(opened.call_args.args[0].toString(), page)
        self.assertTrue(self.tools.pdf_button.isEnabled())

    def test_cancelled_datasheet_does_not_open_a_browser(self):
        self.ready_pdf()
        def cancellable(*args, **kwargs):
            while not kwargs["cancelled"]():
                sleep(0.01)
            raise InterruptedError()
        with patch("microscope_ocr.workers.lookup_datasheet", side_effect=cancellable), \
             patch("microscope_ocr.app.QDesktopServices.openUrl", return_value=True) as opened:
            self.window.search_datasheet()
            self.window.cancel_analysis()
            self.assertTrue(wait_until(lambda: self.tools.pdf_button.isEnabled()))
            opened.assert_not_called()

    def test_opening_adjustments_on_live_feed_does_not_start_auto_analysis(self):
        from PyQt6.QtWidgets import QDialog
        self.window.save_preferences({"auto_analyze_capture": True})
        self.window.latest_frame = sample_result().original
        self.tools.tabs.setCurrentIndex(2)
        with patch("microscope_ocr.app.ImageToolsDialog") as tools, patch.object(self.window.worker, "submit") as submit:
            tools.return_value.exec.return_value = QDialog.DialogCode.Rejected
            self.window.open_image_tools()
            submit.assert_not_called()
        self.assertEqual(self.window.library.count(), 0)

    def test_selected_adjustments_receive_the_straightened_crop(self):
        from PyQt6.QtWidgets import QDialog
        entry = self.set_frame()
        self.tools.angle.setValue(9)
        with patch("microscope_ocr.app.ImageToolsDialog") as dialog:
            dialog.return_value.exec.return_value = QDialog.DialogCode.Rejected
            self.window.open_image_tools()
        self.assertTrue(dialog.call_args.kwargs["manual_region"])
        np.testing.assert_array_equal(dialog.call_args.args[0], entry.crop(self.tools.image))

    def test_alldatasheet_direct_link_uses_the_selected_part(self):
        self.ready_pdf()
        with patch("microscope_ocr.app.QDesktopServices.openUrl", return_value=True) as opened:
            self.tools.site_button.click()
        self.assertEqual(opened.call_args.args[0].toString(), search_url("LM358"))
        self.assertIsNone(self.window.datasheet_worker)

    def test_camera_worker_releases_device_on_stop(self):
        class Capture:
            released = False
            def isOpened(self): return True
            def set(self, *args): return True
            def read(self): return True, np.zeros((48, 64, 3), np.uint8)
            def release(self): self.released = True
        capture = Capture()
        worker = CameraWorker(capture_factory=lambda source: capture)
        frames = []
        worker.frame_ready.connect(frames.append)
        worker.start()
        try:
            self.assertTrue(wait_until(lambda: bool(frames)))
        finally:
            worker.requestInterruption()
            self.assertTrue(worker.wait(2000))
        self.assertTrue(capture.released)


    def test_image_tools_have_live_previews_and_settings_survive_camera_dialog(self):
        values = {**self.window.preferences, "ocr_filter": "median", "auto_rotate": False}
        dialog = ImageToolsDialog(sample_result().original, values, self.window)
        dialog.show()
        APP.processEvents()
        dialog.darkness.setValue(110)
        dialog.refresh_preview()
        self.assertIsNotNone(dialog.mask.item)
        self.assertIsNotNone(dialog.processed.item)
        self.assertEqual(dialog.values()["darkness"], 110)
        self.assertTrue(self.window.save_preferences(dialog.values()))
        settings = SettingsDialog(self.window.preferences, self.window.library.root, self.window)
        self.assertEqual(settings.values()["ocr_filter"], "median")
        self.assertFalse(settings.values()["auto_rotate"])
        self.assertEqual(settings.values()["darkness"], 110)
        settings.close()
        dialog.close()


    def test_adjustment_tabs_explain_and_preview_the_active_target(self):
        dialog = ImageToolsDialog(sample_result().original, self.window.preferences, self.window)
        dialog.show()
        APP.processEvents()
        self.assertIn("GREEN", dialog.preview_hint.text())
        self.assertTrue(dialog.sliders[dialog.darkness].isEnabled())
        dialog.auto_crop.setChecked(False)
        dialog.refresh_preview()
        self.assertFalse(dialog.sliders[dialog.darkness].isEnabled())
        self.assertIn("OFF", dialog.mask_help.text())
        dialog.control_tabs.setCurrentIndex(1)
        self.assertIs(dialog.previews.currentWidget(), dialog.processed)
        before = dialog.processed.item.pixmap().toImage().pixelColor(10, 10).red()
        dialog.brightness.setValue(20)
        dialog.refresh_preview()
        after = dialog.processed.item.pixmap().toImage().pixelColor(10, 10).red()
        self.assertGreater(after, before)
        dialog.apply_and_analyze()
        self.assertTrue(dialog.analyze_now)
        dialog.close()



class RealOCRTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("tesseract"), "Tesseract is not installed")
    def test_upright_and_sideways_synthetic_marking(self):
        image = np.full((160, 600, 3), 30, np.uint8)
        cv2.putText(image, "SN74LS08N", (24, 95), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (245, 245, 245), 4, cv2.LINE_AA)
        for rotated in (image, np.ascontiguousarray(np.rot90(image))):
            reading = recognize_text(rotated)
            # Ambiguous O/0 glyphs may differ in the primary reading. The known
            # marking must remain available among the preprocessing alternatives.
            self.assertIn("SN74LS08N", reading.candidates)
            self.assertGreater(reading.confidence, 40)


if __name__ == "__main__":
    unittest.main()
