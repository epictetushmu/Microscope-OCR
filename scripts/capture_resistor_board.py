"""Capture the mixed workbench using an illustrative board and a bundled chip photo."""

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
from microscope_ocr.resistor_board import RotatedRegion
from microscope_ocr.resistors import COLOR_HEX
from scripts.capture_resistors import example_image
from chip_pipeline import load_image


def example_board():
    board = np.full((740, 1120, 3), (60, 75, 65), np.uint8)
    cv2.putText(board, "ILLUSTRATIVE TEST IMAGE", (32, 714), cv2.FONT_HERSHEY_SIMPLEX, .7, (200, 220, 205), 1, cv2.LINE_AA)
    selections = [("THT", RotatedRegion(325, 210, 420, 100, -22)),
                  ("SMD", RotatedRegion(820, 420, 350, 115, 28)),
                  ("THT", RotatedRegion(310, 580, 330, 80, 10))]
    for index, (kind, region) in enumerate(selections):
        image, (x0, y0, x1, y1) = example_image(kind)
        body = image[y0:y1, x0:x1].copy()
        if index == 2:
            body[:] = (145, 195, 220)
            for color, x in zip(("brown", "black", "red", "gold"), (85, 170, 255, 415)):
                rgb = COLOR_HEX[color].lstrip("#")
                body[:, x:x + 24] = tuple(int(rgb[i:i + 2], 16) for i in (4, 2, 0))
        transform = cv2.getPerspectiveTransform(np.float32([[0, 0], [body.shape[1], 0],
            [body.shape[1], body.shape[0]], [0, body.shape[0]]]), region.corners().astype(np.float32))
        warped = cv2.warpPerspective(body, transform, (board.shape[1], board.shape[0]), flags=cv2.INTER_CUBIC)
        mask = np.zeros(board.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, np.round(region.corners()).astype(np.int32), 255)
        board[mask > 0] = warped[mask > 0]
    return board, selections


def mixed_board():
    board, selections = example_board()
    photo = load_image(ROOT / "images" / "img2.jpg")
    body = photo[96:190, 45:254].copy()
    region = RotatedRegion(798, 165, 300, 135, 9)
    points = np.float32([[0, 0], [body.shape[1], 0], [body.shape[1], body.shape[0]], [0, body.shape[0]]])
    transform = cv2.getPerspectiveTransform(points, region.corners().astype(np.float32))
    warped = cv2.warpPerspective(body, transform, (board.shape[1], board.shape[0]))
    mask = np.zeros(board.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(region.corners()).astype(np.int32), 255)
    board[mask > 0] = warped[mask > 0]
    return board, [("IC", region), *selections]


def main():
    app = create_application([])
    app.setQuitOnLastWindowClosed(False)
    destination = ROOT / "docs" / "screenshots"
    destination.mkdir(parents=True, exist_ok=True)

    def wait_for(predicate, timeout=30):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            app.processEvents()
            if predicate():
                return
            sleep(.02)
        raise RuntimeError("Resistor board screenshot state timed out")

    def capture(window, name):
        for _ in range(5):
            app.processEvents()
            sleep(.03)
        if not window.grab().save(str(destination / name)):
            raise OSError(f"Could not save {name}")
        print(f"Captured {name}", flush=True)

    with TemporaryDirectory(prefix="microscope-board-docs-") as temporary:
        window = MainWindow(temporary)
        window.resize(1366, 768)
        window.show()
        try:
            image, selections = mixed_board()
            window.set_source(image, "Mixed component sample")
            tools = window.workspace
            for kind, region in selections:
                tools.add_region(region, kind)
            window.read_pending()
            wait_for(lambda: not window.busy, timeout=60)
            for ref in ("U1", "R1", "R2"):
                tools.select(ref)
                if ref == "U1":
                    tools.part.setText("SN74LS08N")
                elif not tools.current().value or tools.current().value.ohms != 4700:
                    raise AssertionError(f"Example was not decoded: {ref}")
                tools.confirm_selected()
            tools.select("R3")
            tools.mark_unread()
            tools.notes = "Illustrative board with a bundled chip photograph and generated resistor examples."
            if not window.save_current():
                raise AssertionError(window.statusBar().currentMessage())
            tools.select("R2")
            capture(window, "20-multiple-resistors.png")
            tools.select("R1")
            # Show the actionable review state, then reopen the saved draft.
            window.analyze()
            wait_for(lambda: not window.busy)
            capture(window, "21-rotated-tht-box.png")
            tools.dirty = False
            window._load_scan(window.current_id)
            exported = window.library.export(window.current_id, Path(temporary))
            if len(list((exported / "components").glob("*-crop.png"))) != 4:
                raise AssertionError("Missing component crops in export")
            print("Reopened a mixed inspection with an unread box and exported all four crops.", flush=True)
        finally:
            window.workspace.dirty = False
            window.close()
            wait_for(lambda: not window.worker.isRunning())


if __name__ == "__main__":
    main()
