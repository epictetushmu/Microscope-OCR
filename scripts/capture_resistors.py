"""Capture the real resistor UI with illustrative generated test images.

No microscope, network, model weights, or user library is used. Tesseract reads
the SMD example; the THT example goes through the actual band suggestion code.
"""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from microscope_ocr.app import MainWindow, create_application
from microscope_ocr.resistors import COLOR_HEX
from microscope_ocr.resistor_tools import ResistorToolsDialog


def example_image(kind):
    image = np.full((440, 940, 3), (64, 77, 65), np.uint8)
    cv2.putText(image, "ILLUSTRATIVE TEST IMAGE", (32, 45), cv2.FONT_HERSHEY_SIMPLEX, .7, (200, 220, 205), 1, cv2.LINE_AA)
    cv2.putText(image, f"{kind} resistor example", (32, 405), cv2.FONT_HERSHEY_SIMPLEX, .6, (200, 220, 205), 1, cv2.LINE_AA)
    if kind == "THT":
        roi = (210, 170, 730, 290)
        cv2.line(image, (80, 230), (860, 230), (180, 190, 188), 9)
        image[170:290, 210:730] = (145, 195, 220)
        for color, x in zip(("yellow", "violet", "red", "gold"), (295, 380, 465, 625)):
            rgb = COLOR_HEX[color].lstrip("#")
            image[170:290, x:x + 24] = tuple(int(rgb[i:i + 2], 16) for i in (4, 2, 0))
    else:
        roi = (240, 150, 700, 300)
        image[150:300, 240:700] = 28
        image[150:300, 240:295] = 185
        image[150:300, 645:700] = 185
        cv2.putText(image, "472", (365, 258), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (245, 245, 245), 4, cv2.LINE_AA)
    return image, roi


def main():
    destination = ROOT / "docs" / "screenshots"
    destination.mkdir(parents=True, exist_ok=True)
    app = create_application([])
    app.setQuitOnLastWindowClosed(False)

    def wait_for(predicate, timeout=30):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            app.processEvents()
            if predicate():
                return
            sleep(.02)
        raise RuntimeError("Resistor screenshot state timed out")

    def capture(widget, name):
        for _ in range(4):
            app.processEvents()
            sleep(.03)
        if not widget.grab().save(str(destination / name)):
            raise OSError(f"Could not save {name}")
        print(f"Captured {name}", flush=True)

    with TemporaryDirectory(prefix="microscope-resistor-docs-") as temporary:
        window = MainWindow(temporary)
        window.resize(1440, 900)
        window.show()
        window.inspection_mode.setCurrentIndex(1)
        try:
            for kind, filename in (("THT", "17-resistor-tht.png"), ("SMD", "18-resistor-smd.png")):
                image, roi = example_image(kind)
                dialog = ResistorToolsDialog(image, f"Illustrative {kind} resistor", roi,
                    {**window.preferences, "resistor_kind": kind}, window)
                dialog.show()
                try:
                    wait_for(lambda: dialog.value is not None and not dialog.ocr_running())
                    if dialog.value.ohms != 4700:
                        raise AssertionError(f"Unexpected example decoding: {dialog.value}")
                    dialog.previews.setCurrentWidget(dialog.selected if kind == "THT" else dialog.overlay)
                    capture(dialog, filename)
                    dialog.confirm()
                    record = window.library.save(dialog.result, window.preferences)
                    window.library.update(record["id"], part=record["part"], text=record["text"],
                        notes="Illustrative generated test image.\nNot a microscope photograph or an electrical measurement.")
                    window.refresh_history()
                    window.show_scan(record["id"])
                finally:
                    dialog.close()
                    wait_for(lambda: not dialog.ocr_running())
            window.statusBar().showMessage("Illustrative SMD example · confirmed value overlay saved locally")
            capture(window, "19-resistor-overlay.png")
        finally:
            window.close()
            wait_for(lambda: not window.worker.isRunning())


if __name__ == "__main__":
    main()
