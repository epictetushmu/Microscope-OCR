"""A restrained desktop palette and the bundled Lucide icons."""

from functools import lru_cache
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPixmap


@lru_cache(maxsize=48)
def icon(name, color="#dce8f1"):
    file = Path(__file__).resolve().parents[1] / "assets" / "lucide" / f"{name}.png"
    source = QPixmap(str(file))
    result = QIcon()
    for scale in (1, 2):
        size = 20 * scale
        pixels = source.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        painter = QPainter(pixels)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.fillRect(pixels.rect(), QColor(color))
        painter.end()
        pixels.setDevicePixelRatio(scale)
        result.addPixmap(pixels)
    return result


STYLE = """
QMainWindow, QDialog { background: #151d26; color: #ecf2f7; }
QWidget { font-family: 'IBM Plex Sans', 'DejaVu Sans', sans-serif; font-size: 13px; color: #ecf2f7; }
QToolBar#workbar { background: #19242e; border: 0; border-bottom: 1px solid #334351; spacing: 5px; padding: 7px 10px; }
QToolBar#capturebar { background: #151f29; border: 0; border-bottom: 1px solid #334351; spacing: 7px; padding: 4px 10px; }
QToolBar::separator { width: 1px; background: #3a4b58; margin: 3px 4px; }
QToolButton {
 background: transparent; padding: 7px 8px; border: 1px solid transparent; border-radius: 6px;
}
QToolButton:hover { background: #273745; border-color: #425667; }
QToolButton#captureToggle { background: #222f3b; border-color: #394d5d; }
QToolButton#captureToggle:hover { background: #2a3b49; }
QToolButton#captureToggle:checked { background: #233f37; border-color: #65cfb0; }
QToolButton:pressed, QToolButton:checked { background: #233f37; border-color: #65cfb0; }
QToolButton:disabled { color: #7e8f9e; }
QToolButton[primary="true"], QPushButton[primary="true"] { background: #79e1c4; color: #122c25; border-color: #79e1c4; font-weight: 700; }
QToolButton[primary="true"]:hover, QPushButton[primary="true"]:hover { background: #9af0d7; }
QToolButton[primary="true"]:disabled, QPushButton[primary="true"]:disabled { background: #263745; border-color: #314654; color: #9bafbf; }
QToolButton::menu-button { width: 15px; border: 0; background: #263743; border-radius: 4px; }
QToolButton::menu-arrow, QComboBox::down-arrow { image: url("__ICONS__/chevron-down.png"); width: 10px; height: 10px; }
QLabel#brandMark { background: #233d38; border-radius: 7px; }
QDockWidget { background: #18222c; titlebar-close-icon: none; titlebar-normal-icon: none; }
QDockWidget::title { background: #1e2b37; border-bottom: 1px solid #324352; padding: 8px 12px; text-align: left; }
QMainWindow::separator { width: 4px; height: 4px; background: #334351; }
QFrame#frameBar, QFrame#reviewFooter { background: #19242e; border-top: 1px solid #334351; }
QWidget#inspectorPanel, QWidget#libraryPanel { background: #18222c; }
QLabel#appTitle { font-size: 17px; font-weight: 700; }
QLabel#selectionValue { font-size: 19px; font-weight: 700; }
QLabel#monospace, QLineEdit#monospace, QPlainTextEdit#monospace {
 font-family: 'IBM Plex Mono', 'DejaVu Sans Mono', monospace;
}
QLabel#reviewBadge { padding: 3px 8px; border-radius: 5px; background: #2a3845; color: #dde8ef; font-weight: 600; }
QLabel#reviewBadge[tone="confirmed"] { color: #a4f3dc; background: #224138; }
QLabel#reviewBadge[tone="review"] { color: #f9d5a5; background: #46382c; }
QTreeView { background: #19242e; alternate-background-color: #1d2933; border: 1px solid #334351; outline: none; }
QTreeView::item { padding: 5px 8px; border: none; }
QTreeView::item:selected { background: #2a453f; color: #f4fbf8; }
QHeaderView::section { background: #21303c; color: #b6c8d6; padding: 5px 8px; border: none; border-bottom: 1px solid #384b5b; }
QFrame#sidebar { background: #10161f; border-right: 1px solid #293445; }
QFrame#inspector { background: #18212d; border-left: 1px solid #293445; }
QWidget#processingControls { background: #18212d; }
QScrollArea { background: #18212d; border: 1px solid #293445; }
QScrollArea#componentFields { border: 0; background: #18222c; }
QLabel#sectionTitle { font-size: 16px; font-weight: 600; }
QLabel#eyebrow { color: #8d9cb2; font-size: 10px; font-weight: 600; letter-spacing: 1px; }
QLabel#muted { color: #adbdcc; }
QLabel#badge { color: #86e5c4; background: #183a32; border: 1px solid #2c5a4a; padding: 6px 10px; border-radius: 6px; }
QPushButton { background: #253441; border: 1px solid #415361; border-radius: 6px; padding: 6px 10px; font-weight: 500; }
QPushButton:hover { background: #34465d; border-color: #59728e; }
QPushButton:pressed, QPushButton:checked { background: #225044; border-color: #71e6bf; }
QPushButton:disabled { background: #202c37; color: #8294a5; border-color: #304151; }
QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
 background: #111b24; border: 1px solid #3b4e60; border-radius: 5px; padding: 5px 7px; selection-background-color: #285d50;
}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus { border-color: #71e6bf; }
QComboBox QAbstractItemView { background: #1c2838; selection-background-color: #2b5147; }
QListWidget { background: transparent; border: none; outline: none; }
QListWidget::item { padding: 11px 8px; border-bottom: 1px solid #243042; border-radius: 5px; }
QListWidget::item:selected { background: #223f3b; color: #aaf2d8; }
QListWidget::item:hover { background: #1d2b3c; }
QTabWidget::pane { border: 1px solid #2c394d; border-radius: 6px; }
QTabBar::tab { background: #1b2833; color: #b4c3d1; padding: 7px 13px; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #adf1d9; border-bottom-color: #71e6bf; background: #21332f; }
QGraphicsView { border: 1px solid #334351; border-radius: 5px; }
QSplitter::handle { background: #243042; width: 3px; height: 3px; }
QProgressBar { background: #172330; border: none; border-radius: 3px; min-height: 4px; max-height: 4px; }
QProgressBar::chunk { background: #71e6bf; border-radius: 3px; }
QStatusBar { background: #10161f; color: #97a9c1; border-top: 1px solid #293445; }
QToolTip { color: #eaf5ef; background: #263c37; border: 1px solid #5a8b79; padding: 6px; }
QScrollBar:vertical { background: #17212f; width: 8px; }
QScrollBar::handle:vertical { background: #43536b; border-radius: 4px; min-height: 20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #17212f; height: 8px; }
QScrollBar::handle:horizontal { background: #43536b; border-radius: 4px; min-width: 20px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QSlider::groove:horizontal { background: #35475b; height: 5px; border-radius: 2px; }
QSlider::handle:horizontal { background: #71e6bf; width: 13px; margin: -4px 0; border-radius: 6px; }
QMenu { background: #1e2b3b; border: 1px solid #3d5069; }
QMenuBar { background: #10161f; color: #b6c4d7; }
QMenuBar::item { padding: 5px 12px; background: transparent; }
QMenuBar::item:selected { background: #294239; color: #d7ffee; }
QMenu::item { padding: 8px 26px; }
QMenu::item:selected { background: #2c5146; }
""".replace("__ICONS__", (Path(__file__).resolve().parents[1] / "assets" / "lucide").as_posix())
