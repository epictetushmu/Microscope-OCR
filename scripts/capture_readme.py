"""Capture real application views using bundled photos and a temporary library.

Run from any directory with this checkout's Python environment. No camera is
opened and the user's inspection library and preferences are not modified.
"""

import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtCore import QPointF, Qt, QTimer
from PyQt6.QtTest import QTest

from chip_pipeline import load_image
from microscope_ocr.app import MainWindow, create_application
from microscope_ocr.engine import ScanEngine
from microscope_ocr.image_tools import ImageToolsDialog
from microscope_ocr.datasheets import lookup_datasheet
from microscope_ocr.widgets import SettingsDialog


def main():
    destination = ROOT / "docs" / "screenshots"
    destination.mkdir(parents=True, exist_ok=True)
    app = create_application([])
    app.setQuitOnLastWindowClosed(False)

    def settle():
        for _ in range(4):
            app.processEvents()
            sleep(0.03)

    def capture(widget, filename):
        settle()
        path = destination / filename
        if not widget.grab().save(str(path)):
            raise OSError(f"Could not save {path}")
        print(f"Captured {filename}", flush=True)

    with TemporaryDirectory(prefix="microscope-docs-") as temporary:
        window = MainWindow(Path(temporary) / "library")
        window.resize(1366, 850)
        window.show()
        engine = ScanEngine()
        records = {}
        board_name = "circuit-board-showing-closeup-of-surface-mounted-ic-chip-F0WJT6-4160822295.jpg"
        try:
            for name in ("img2.jpg", board_name):
                print(f"Analyzing bundled sample {name}", flush=True)
                result = engine.analyze(load_image(ROOT / "images" / name), f"images/{name}", window.preferences)
                record = window.library.save(result, window.preferences)
                records[name] = record
            board = records[board_name]
            window.library.update(board["id"], part="A3958SLB", text=board["text"],
                                  notes="Example inspection of the bundled circuit-board photo.\n\n"
                                        "Part marking checked visually: A3958SLB.\n"
                                        "The original OCR reading is retained with this scan.\n\n"
                                        "No electrical measurements were made.")
            window.refresh_history()
            window.show_scan(board["id"])
            window.statusBar().showMessage("Sample inspection · reviewed part number · changes saved locally")
            capture(window, "01-inspection.png")

            window.tabs.setCurrentIndex(1)
            capture(window, "02-original-image.png")

            window.tabs.setCurrentIndex(0)
            window.crop_tabs.setCurrentIndex(1)
            capture(window, "03-ocr-input.png")

            window.crop_tabs.setCurrentIndex(0)
            window.details_tabs.setCurrentIndex(1)
            capture(window, "04-inspection-notes.png")

            window.details_tabs.setCurrentIndex(0)
            window.search.setText("A3958SLB")
            window.refresh_history()
            capture(window, "05-library-search.png")
            window.search.clear()
            window.refresh_history()

            window.show_scan(records["img2.jpg"]["id"])
            window.region_button.setChecked(True)
            settle()
            view = window.inspection_view
            start = view.mapFromScene(QPointF(45, 99))
            finish = view.mapFromScene(QPointF(253, 175))
            QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
            QTest.mouseMove(view.viewport(), finish, delay=80)
            QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=finish)
            if view.region is None:
                raise RuntimeError("The manual selection did not reach the image viewer")
            capture(window, "06-manual-region.png")

            window.clear_region()
            window.tabs.setCurrentIndex(2)
            window.statusBar().showMessage("Camera workspace · no camera connected for these documentation screenshots")
            capture(window, "07-camera-workspace.png")

            window.show_scan(board["id"])
            dialog = SettingsDialog(window.preferences, window.library.root, window)
            dialog.show()
            capture(dialog, "08-settings.png")
            dialog.close()

            captured_dialog = []
            def capture_raw_reading():
                active = app.activeModalWidget()
                if active is not None:
                    capture(active, "09-raw-ocr-reading.png")
                    captured_dialog.append(True)
                    active.accept()
            QTimer.singleShot(100, capture_raw_reading)
            window.show_raw_reading()
            if not captured_dialog:
                raise RuntimeError("Raw OCR dialog was not captured")

            directory = window.library.directory(board["id"])
            for source, target in (("original.png", "10-source-photo.png"),
                                   ("annotated.png", "11-segmentation-overlay.png"),
                                   ("mask.png", "12-component-mask.png"),
                                   ("crop.png", "13-straightened-crop.png")):
                shutil.copyfile(directory / source, destination / target)
                print(f"Copied actual inspection artifact {target}", flush=True)

            tools = ImageToolsDialog(window.source_image, window.preferences, window)
            tools.show()
            capture(tools, "14-image-tools-mask.png")
            tools.filter.setCurrentIndex(tools.filter.findData("median"))
            tools.brightness.setValue(15)
            tools.contrast.setValue(120)
            tools.adaptive.setChecked(True)
            tools.refresh_preview()
            tools.previews.setCurrentWidget(tools.processed)
            tools.controls_scroll.verticalScrollBar().setValue(0)
            capture(tools, "16-image-tools-ocr.png")
            tools.close()

            # The bundled SN74LS08N package belongs to the SN74LS08 family. This
            # explicit family query illustrates a real manufacturer PDF lookup;
            # the app never strips package suffixes without a user's edit.
            window.show_scan(records["img2.jpg"]["id"])
            window.part.setText("SN74LS08")
            window.save_changes()
            print("Looking up the SN74LS08 family PDF for the download screenshot", flush=True)
            pdf = lookup_datasheet("SN74LS08", window.library.root / "datasheets", budget=15)
            if pdf.path:
                window.library.attach_datasheet(window.current_id, pdf.part, pdf.path, pdf.url)
                window.refresh_datasheet(force=True)
                window.update_actions()
                window.statusBar().showMessage("Downloaded manufacturer PDF for SN74LS08 · sample package marked SN74LS08N")
                capture(window, "15-saved-datasheet.png")
            else:
                print("PDF source unavailable; keeping any previously captured PDF screenshot", flush=True)
        finally:
            window.close()
            deadline = monotonic() + 30
            while window.isVisible() and monotonic() < deadline:
                app.processEvents()
                sleep(0.03)
            if window.worker.isRunning():
                raise RuntimeError("Documentation capture did not shut down its worker")
    print(f"Screenshots saved to {destination}", flush=True)


if __name__ == "__main__":
    main()
