"""Capture the desktop workbench with bundled photos and a temporary library."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chip_pipeline import load_image
from microscope_ocr.app import MainWindow, create_application
from microscope_ocr.image_tools import ImageToolsDialog
from microscope_ocr.widgets import SettingsDialog


def main():
    directory = ROOT / "docs" / "screenshots"
    directory.mkdir(parents=True, exist_ok=True)
    app = create_application([])
    app.setQuitOnLastWindowClosed(False)

    def wait_for(predicate, timeout=65):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            app.processEvents()
            if predicate():
                return
            sleep(.02)
        raise TimeoutError("The workbench did not finish in time.")

    def capture(widget, name):
        for _ in range(5):
            app.processEvents()
            sleep(.025)
        if not widget.grab().save(str(directory / name)):
            raise OSError(f"Cannot save {name}")
        print(f"Captured {name}", flush=True)

    with TemporaryDirectory(prefix="microscope-workbench-docs-") as root:
        window = MainWindow(root)
        window.resize(1366, 768)
        window.show()
        try:
            path = ROOT / "images/img2.jpg"
            window.set_source(load_image(path), path.name)
            start = monotonic()
            window.find_chip()
            wait_for(lambda: not window.busy)
            if window.workspace.current() is None:
                raise RuntimeError("The sample chip was not detected.")
            print(f"Chip box ready in {monotonic() - start:.2f} seconds.", flush=True)
            capture(window, "22-chip-box-ready.png")
            start = monotonic()
            window.analyze()
            wait_for(lambda: not window.busy)
            entry = window.workspace.current()
            print(f"OCR in {monotonic() - start:.2f} seconds. Suggested part: {entry.part!r}", flush=True)
            window.workspace.part.setText("SN74LS08N")
            window.workspace.marking.setPlainText("SN74LS08N\nRQ8545A")
            window.workspace.confirm_selected()
            window.workspace.notes = "Bundled SN74LS08N reference photo. Marking checked against the crop."
            window.save_current()
            capture(window, "23-chip-review.png")

            dialog = ImageToolsDialog(window.workspace.image, window.preferences, window)
            dialog.show()
            try:
                capture(dialog, "24-workbench-mask-tools.png")
                dialog.previews.setCurrentWidget(dialog.processed)
                dialog.brightness.setValue(15)
                dialog.contrast.setValue(120)
                dialog.refresh_preview()
                capture(dialog, "25-workbench-text-tools.png")
            finally:
                dialog.close()

            settings = SettingsDialog(window.preferences, window.library.root, window)
            settings.show()
            capture(settings, "26-workbench-settings.png")
            settings.close()
            window.workspace.tabs.setCurrentIndex(2)
            capture(window, "27-workbench-live.png")
        finally:
            window.workspace.dirty = False
            window.close()
            wait_for(lambda: not window.worker.isRunning())


if __name__ == "__main__":
    main()
