"""Desktop workbench for capture, component review, and inspection records."""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sqlite3
import sys

from PyQt6.QtCore import QLibraryInfo, QSettings, QSize, Qt, QTimer, QUrl
from PyQt6.QtGui import QAction, QDesktopServices, QIcon, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QApplication, QComboBox, QDialog, QDialogButtonBox, QDockWidget,
    QFileDialog, QFormLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
    QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QSizePolicy, QToolBar, QToolButton,
    QVBoxLayout, QWidget,
)

from chip_pipeline import IMAGE_EXTENSIONS, ROOT, load_image
from .datasheets import search_url
from .image_tools import ImageToolsDialog
from .inspection_workspace import INSPECTION, LIVE, InspectionWorkspace, label
from .resistor_board import RotatedRegion
from .storage import ScanLibrary
from .theme import STYLE, icon
from .widgets import DEFAULT_SETTINGS, SettingsDialog
from .workers import AnalysisWorker, CameraWorker, DatasheetWorker

LOGGER = logging.getLogger("microscope_ocr")


def default_data_directory() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "microscope-ocr"


def create_application(argv=None):
    if "cv2" in os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", ""):
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)
    if "cv2" in os.environ.get("QT_QPA_FONTDIR", ""):
        os.environ.pop("QT_QPA_FONTDIR")
    app = QApplication.instance() or QApplication(argv or [])
    app.setApplicationName("Microscope OCR")
    app.setOrganizationName("MicroscopeOCR")
    app.setDesktopFileName("microscope-ocr")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    app.setWindowIcon(QIcon(str(ROOT / "assets" / "icon.png")))
    return app


class MainWindow(QMainWindow):
    def __init__(self, data_directory=None):
        super().__init__()
        self.library = ScanLibrary(data_directory or default_data_directory())
        self.settings_path = self.library.root / "settings.json"
        self.preferences = dict(DEFAULT_SETTINGS)
        try:
            if self.settings_path.is_file():
                values = json.loads(self.settings_path.read_text(encoding="utf-8"))
                if not isinstance(values, dict):
                    raise ValueError("Settings must be a JSON object")
                if "component_kind" not in values and values.get("inspection_mode") == "resistor":
                    values["component_kind"] = values.get("resistor_kind", "THT")
                self.preferences.update(values)
        except (OSError, ValueError, TypeError):
            LOGGER.warning("Could not read settings from %s", self.settings_path)
        self.window_settings = QSettings(str(self.library.root / "window.ini"), QSettings.Format.IniFormat)
        self.current_id = None
        self.latest_frame = None
        self.camera = None
        self.datasheet_worker = None
        self.pdf_key = None
        self.saved_pdf = None
        self.busy = False
        self.job = None
        self.find_read_after = False
        self.auto_save_read = False
        self.detected_ref = None
        self.read_errors = []
        self.batch = deque()
        self.batch_saved = self.batch_failed = 0
        self.last_batch_id = None
        self.closing = False
        self.setWindowTitle("Microscope OCR")
        self.setAcceptDrops(True)
        self.resize(1420, 860)
        self.setMinimumSize(1080, 720)

        self.workspace = InspectionWorkspace(self.preferences)
        self.setCentralWidget(self.workspace)
        self._build_library()
        self.inspector_dock = QDockWidget("Component inspector", self)
        self.inspector_dock.setObjectName("componentInspector")
        self.inspector_dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.inspector_dock.setWidget(self.workspace.inspector)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.inspector_dock)
        self._build_toolbar()
        self._build_menus()
        self._build_status()
        self.worker = AnalysisWorker(self.library, self)
        self.worker.progress.connect(self.statusBar().showMessage)
        self.worker.detection_ready.connect(self.detection_ready)
        self.worker.detection_finished.connect(self.detection_finished)
        self.worker.detection_missing.connect(self.batch_item_missing)
        self.worker.region_ready.connect(self.region_ready)
        self.worker.region_failed.connect(self.region_failed)
        self.worker.readings_finished.connect(self.readings_finished)
        self.worker.completed.connect(self.batch_item_saved)
        self.worker.failed.connect(self.analysis_failed)
        self.worker.cancelled.connect(self.analysis_cancelled)
        self.worker.start()
        self.workspace.changed.connect(self.update_actions)
        self.workspace.message.connect(self.statusBar().showMessage)
        self.workspace.notes_requested.connect(self.edit_notes)
        self.workspace.pdf_requested.connect(self.search_datasheet)
        self.workspace.site_requested.connect(self.open_alldatasheet)
        self.workspace.tabs.currentChanged.connect(self.update_actions)
        self.workspace.canvas.add_mode_changed.connect(self.sync_add_button)
        QApplication.instance().focusChanged.connect(self.update_actions)
        self.refresh_history()
        geometry = self.window_settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
        state = self.window_settings.value("workbench")
        if not state or not self.restoreState(state):
            self.resizeDocks([self.library_dock, self.inspector_dock], [218, 326], Qt.Orientation.Horizontal)
        self.update_actions()
        self.statusBar().showMessage("Open an image or connect a microscope to begin.")

    def _action(self, title, slot, *, asset=None, shortcut=None, hint=None):
        action = QAction(icon(asset) if asset else QIcon(), title, self)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        if hint:
            action.setToolTip(hint)
        action.triggered.connect(slot)
        return action

    def _build_library(self):
        dock = QDockWidget("Inspection library", self)
        dock.setObjectName("inspectionLibrary")
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable)
        panel = QWidget()
        panel.setObjectName("libraryPanel")
        panel.setMinimumWidth(192)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 8)
        layout.setSpacing(7)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search inspections…")
        self.search.setClearButtonEnabled(True)
        layout.addWidget(self.search)
        self.history = QListWidget()
        self.history.setWordWrap(True)
        self.history.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.history.itemClicked.connect(lambda item: self.show_scan(item.data(Qt.ItemDataRole.UserRole)))
        self.history.itemActivated.connect(lambda item: self.show_scan(item.data(Qt.ItemDataRole.UserRole)))
        layout.addWidget(self.history, 1)
        self.library_count = label("", "muted")
        layout.addWidget(self.library_count)
        self.search_timer = QTimer(self)
        self.search_timer.setSingleShot(True)
        self.search_timer.setInterval(160)
        self.search_timer.timeout.connect(self.refresh_history)
        self.search.textChanged.connect(lambda: self.search_timer.start())
        dock.setWidget(panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self.library_dock = dock

    def _build_toolbar(self):
        self.open_action = self._action("Open", self.open_images, asset="folder-open", shortcut="Ctrl+O")
        self.camera_action = self._action("Camera", self.toggle_camera, asset="video")
        self.capture_action = self._action("Capture", self.capture_frame, asset="camera", shortcut="Space",
                                           hint="Freeze a frame · Space")
        self.add_box_action = self._action("Add box", self.begin_add, asset="plus", shortcut="R",
                                          hint="Draw a component box · R. Use the arrow to pick its type.")
        self.read_action = self._action("Read", self.analyze, asset="scan-text", shortcut="F5",
                                       hint="Read the selected box · F5")
        self.read_all_action = self._action("Read pending boxes", self.read_pending, hint="Read each unconfirmed box in order")
        self.save_action = self._action("Save", self.save_current, asset="save", shortcut="Ctrl+S")
        self.export_action = self._action("Export", self.export_scan, asset="file-down")
        self.image_tools_action = self._action("Image tools", self.open_image_tools, asset="sliders-horizontal", shortcut="Ctrl+I")
        self.settings_action = self._action("Settings", self.open_settings, asset="settings-2")
        self.find_action = self._action("Find chip in frame", self.find_chip)
        self.remove_action = self._action("Remove selected box", self.workspace.remove_selected)
        self.cancel_action = self._action("Cancel", self.cancel_analysis, asset="x", shortcut="Escape")
        self.library_action = self.library_dock.toggleViewAction()
        self.library_action.setText("Library")
        self.library_action.setIcon(icon("panel-left"))

        bar = QToolBar("Workbench")
        bar.setObjectName("workbar")
        bar.setMovable(False)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        bar.setIconSize(QSize(17, 17))
        brand_mark = QLabel()
        brand_mark.setObjectName("brandMark")
        brand_mark.setPixmap(icon("aperture", "#9cf0d8").pixmap(19, 19))
        brand_mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        brand_mark.setFixedSize(30, 30)
        bar.addWidget(brand_mark)
        brand = QLabel("Microscope OCR")
        brand.setObjectName("appTitle")
        bar.addWidget(brand)
        bar.addSeparator()
        bar.addAction(self.open_action)
        bar.addAction(self.camera_action)
        bar.addAction(self.capture_action)
        bar.widgetForAction(self.capture_action).setProperty("primary", True)
        bar.addSeparator()
        box_menu = QMenu(self)
        for text, kind in (("IC · marking", "IC"), ("THT · color bands", "THT"), ("SMD · printed code", "SMD")):
            box_menu.addAction(text, lambda checked=False, kind=kind: self.begin_add_kind(kind))
        box_menu.addSeparator()
        box_menu.addAction(self.remove_action)
        self.box_button = self._split_button(self.add_box_action, box_menu, bar)
        self.box_button.setCheckable(True)
        read_menu = QMenu(self)
        read_menu.addAction(self.read_all_action)
        read_menu.addAction(self.find_action)
        self._split_button(self.read_action, read_menu, bar)
        bar.addSeparator()
        bar.addAction(self.save_action)
        bar.addAction(self.export_action)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        bar.addAction(self.library_action)
        bar.addAction(self.settings_action)
        self.addToolBar(bar)

        self.addToolBarBreak()
        capture_bar = QToolBar("Capture controls")
        capture_bar.setObjectName("capturebar")
        capture_bar.setMovable(False)
        capture_bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        capture_bar.setIconSize(QSize(16, 16))
        self.camera_badge = label("Camera off", "reviewBadge")
        capture_bar.addWidget(self.camera_badge)
        self.capture_auto_button = QToolButton()
        self.capture_auto_button.setObjectName("captureToggle")
        self.capture_auto_button.setCheckable(True)
        self.capture_auto_button.setToolTip("AUTO reads after capture. MANUAL displays the box and waits for Read.")
        self.capture_auto_button.toggled.connect(lambda enabled: self.save_preferences({"auto_analyze_capture": enabled}))
        capture_bar.addWidget(self.capture_auto_button)
        self.detection_button = QToolButton()
        self.detection_button.setObjectName("captureToggle")
        self.detection_button.setCheckable(True)
        self.detection_button.setToolTip("Find a chip box on capture. Turn this off to box other parts by hand.")
        self.detection_button.toggled.connect(lambda enabled: self.save_preferences({"auto_crop": enabled}))
        capture_bar.addWidget(self.detection_button)
        capture_bar.addSeparator()
        capture_bar.addAction(self.image_tools_action)
        self.save_label = label("", "muted")
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        capture_bar.addWidget(spacer)
        capture_bar.addWidget(self.save_label)
        self.addToolBar(capture_bar)

    @staticmethod
    def _split_button(action, menu, bar):
        button = QToolButton()
        button.setDefaultAction(action)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setMenu(menu)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        bar.addWidget(button)
        return button

    def _build_menus(self):
        menu = self.menuBar().addMenu("File")
        menu.addAction(self.open_action)
        self.batch_action = self._action("Analyze image folder…", self.open_folder)
        menu.addAction(self.batch_action)
        menu.addAction(self.save_action)
        menu.addAction(self.export_action)
        menu.addAction("Export library CSV…", self.export_csv)
        menu.addSeparator()
        menu.addAction("Open library folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.library.root))))
        menu.addAction(self._action("Quit", self.close, shortcut="Ctrl+Q"))
        inspect = self.menuBar().addMenu("Inspect")
        for action in (self.capture_action, self.add_box_action, self.find_action, self.read_action,
                       self.read_all_action, self.remove_action, self.image_tools_action, self.cancel_action):
            inspect.addAction(action)
        inspect.addAction("Adjust chip mask…", lambda: self.open_image_tools(mask=True))
        inspect.addAction("Inspection notes…", self.edit_notes)
        inspect.addAction("Original reading…", self.show_raw_reading)
        help_menu = self.menuBar().addMenu("Help")
        help_menu.addAction("Quick start", self.quick_start)

    def _build_status(self):
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(85)
        self.cancel_button = QToolButton()
        self.cancel_button.setDefaultAction(self.cancel_action)
        self.cancel_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().addPermanentWidget(self.cancel_button)

    def sync_add_button(self, enabled):
        self.box_button.setChecked(enabled)

    def update_actions(self, *_):
        workspace = self.workspace
        entry = workspace.current()
        live = workspace.tabs.currentIndex() == LIVE
        image_ready = workspace.image is not None
        available = self.latest_frame is not None if live else image_ready
        typing = isinstance(QApplication.focusWidget(), (QLineEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox))
        reading_ready = not self.busy and available
        self.open_action.setEnabled(not self.busy)
        self.camera_action.setEnabled(not self.closing)
        self.capture_action.setEnabled(self.latest_frame is not None and not self.busy)
        self.capture_action.setShortcut(QKeySequence() if typing else QKeySequence("Space"))
        self.add_box_action.setEnabled(available and self.job != "batch")
        self.add_box_action.setShortcut(QKeySequence() if typing else QKeySequence("R"))
        self.add_box_action.setText(f"Add {workspace.new_kind}")
        self.read_action.setEnabled(reading_ready)
        self.read_all_action.setEnabled(not self.busy and any(not item.confirmed for item in workspace.entries))
        self.find_action.setEnabled(available and not self.busy)
        self.remove_action.setEnabled(entry is not None and self.job != "batch")
        self.save_action.setEnabled(image_ready and (workspace.dirty or self.current_id is None) and self.job != "batch")
        self.export_action.setEnabled(image_ready and self.job != "batch")
        self.batch_action.setEnabled(not self.busy)
        self.history.setEnabled(not self.busy)
        self.image_tools_action.setEnabled(available and not self.busy)
        self.settings_action.setEnabled(not self.busy)
        for button, setting, text in (
            (self.capture_auto_button, "auto_analyze_capture", "After capture: AUTO" if self.preferences["auto_analyze_capture"] else "After capture: MANUAL"),
            (self.detection_button, "auto_crop", "Find chip: ON" if self.preferences["auto_crop"] else "Find chip: OFF"),
        ):
            button.blockSignals(True)
            button.setChecked(self.preferences[setting])
            button.setText(text)
            button.setEnabled(not self.busy)
            button.blockSignals(False)
        if workspace.dirty:
            self.save_label.setText("Unsaved changes")
        elif self.current_id:
            ready = workspace.entries and all(item.confirmed for item in workspace.entries)
            self.save_label.setText("Inspection saved" if ready else "Draft saved")
        else:
            self.save_label.setText("")
        self.refresh_datasheet()
        looking = self.datasheet_worker is not None and self.datasheet_worker.isRunning()
        self.cancel_action.setEnabled(self.busy or looking)
        self.cancel_button.setVisible(self.busy or looking)
        self.progress.setVisible(self.busy or looking)

    def refresh_history(self):
        selected = self.current_id
        self.history.clear()
        for record in self.library.list(self.search.text()):
            stamp = datetime.fromisoformat(record["created"]).astimezone().strftime("%d %b · %H:%M")
            summary = "Draft" if record["method"] == "Inspection draft" else "Saved"
            item = QListWidgetItem(f"{record['part'] or Path(record['source']).name}\n{stamp}  ·  {summary}")
            item.setData(Qt.ItemDataRole.UserRole, record["id"])
            item.setToolTip(record["source"])
            self.history.addItem(item)
            if record["id"] == selected:
                self.history.setCurrentItem(item)
        count = self.library.count()
        self.library_count.setText(f"{count} inspection" + ("s" if count != 1 else ""))

    def set_source(self, image, source):
        self.current_id = None
        self.history.clearSelection()
        self.workspace.load_image(image, source, title=Path(source).name)
        self.statusBar().showMessage("Image ready · Add box to select a part, or Read to find the chip.")

    def load_source(self, path):
        if self.busy:
            return False
        try:
            path = Path(path).resolve()
            image = load_image(path)
        except (OSError, ValueError) as error:
            self.problem(f"Cannot open the image. {error}")
            return False
        if not self.maybe_leave():
            return False
        self.set_source(image, str(path))
        return True

    def open_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Open component photos", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.avif)")
        self.import_images(paths)

    def import_images(self, paths):
        if len(paths) == 1:
            self.load_source(paths[0])
        elif paths:
            self.start_batch(paths)

    def save_current(self):
        if self.workspace.image is None or self.job == "batch":
            return None
        if self.current_id and not self.workspace.dirty:
            return self.current_id
        try:
            record = self.library.save(self.workspace.snapshot(), self.preferences, previous_id=self.current_id)
        except (OSError, ValueError, sqlite3.Error) as error:
            self.problem(f"Could not save this inspection. {error}")
            return None
        self.current_id = record["id"]
        self.workspace.dirty = False
        self.refresh_history()
        self.update_actions()
        count = len(self.workspace.entries)
        self.statusBar().showMessage(f"{record['method']} saved · {count} " + ("box" if count == 1 else "boxes"))
        return self.current_id

    def maybe_leave(self):
        if not self.workspace.dirty:
            return True
        buttons = QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel
        decision = QMessageBox.question(self, "Save this inspection?",
            "Save the current image and boxes before leaving? Unfinished readings can be saved as a draft.",
            buttons, QMessageBox.StandardButton.Save)
        if decision == QMessageBox.StandardButton.Save:
            return self.save_current() is not None
        return decision == QMessageBox.StandardButton.Discard

    def _load_scan(self, scan_id):
        details = self.library.details(scan_id)
        directory = self.library.directory(scan_id)
        image = load_image(directory / "original.png")
        metadata = details.get("segmentation") or {}
        component_type = metadata.get("component_type")
        if component_type == "inspection":
            records = metadata["components"]
        elif component_type == "resistor_board":
            records = metadata["resistors"]
        elif component_type == "resistor":
            old = metadata["resistor"]
            region = RotatedRegion.from_roi(metadata["roi"])
            records = [{**old, "ref": "R1", "region": region.metadata(),
                        "band_count": len(old.get("bands", [])) or 4}]
        else:
            if metadata.get("body_quad") is not None:
                region = RotatedRegion.from_quad(metadata["body_quad"], image)
            else:
                h, w = image.shape[:2]
                region = RotatedRegion.from_roi(metadata.get("roi", (0, 0, w, h)))
            records = [dict(ref="U1", kind="IC", region=region.metadata(), part=details["part"],
                marking=details["text"], raw_ocr_text=details.get("raw_text", ""),
                ocr_candidates=details.get("candidates", []), ocr_confidence=details["confidence"],
                mask_file="mask.png" if "mask.png" in details.get("files", []) else None,
                detection=metadata)]
        self.workspace.load_image(image, details["source"], records, title=details["part"], notes=details["notes"], directory=directory)
        self.current_id = scan_id
        self.refresh_history()
        self.update_actions()
        count = len(records)
        self.statusBar().showMessage(f"Opened {count} component " + ("box" if count == 1 else "boxes") + " from the library.")

    def show_scan(self, scan_id):
        if self.busy or (scan_id == self.current_id and not self.workspace.dirty):
            return
        if not self.maybe_leave():
            self.refresh_history()
            return
        try:
            self._load_scan(scan_id)
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
            self.problem(f"Cannot open the saved inspection. {error}")

    def begin_add_kind(self, kind):
        self.workspace.new_kind = kind
        self.save_preferences({"component_kind": kind})
        self.begin_add()

    def begin_add(self):
        if self.workspace.tabs.currentIndex() == LIVE and not self.capture_frame(run_auto=False):
            return
        if self.workspace.image is not None:
            self.workspace.begin_add()

    def set_busy(self, job):
        self.job = job
        self.busy = job is not None
        self.update_actions()

    def find_chip(self, checked=False, *, read_after=False, save_after=False):
        if self.busy:
            return
        if self.workspace.tabs.currentIndex() == LIVE and not self.capture_frame(run_auto=False):
            return
        if self.workspace.image is None:
            return
        self.workspace.tabs.setCurrentIndex(INSPECTION)
        self.workspace.canvas.set_adding(False)
        self.detected_ref = None
        self.find_read_after = read_after
        self.auto_save_read = save_after
        self.set_busy("find")
        self.statusBar().showMessage("Finding the chip box…")
        self.worker.submit(self.workspace.image, self.workspace.source,
                           {**self.preferences, "auto_crop": True}, preview_only=True)

    def detection_ready(self, preview):
        if self.closing or self.job != "find" or preview.mask is None:
            return
        try:
            entry = self.workspace.add_detected(preview)
        except ValueError as error:
            LOGGER.info("Could not create an editable detection box. %s", error)
            return
        if entry:
            self.detected_ref = entry.ref
            self.statusBar().showMessage(f"{entry.ref} · chip box ready")

    def detection_finished(self):
        if self.closing:
            return
        entry = next((item for item in self.workspace.entries if item.ref == self.detected_ref), None)
        self.set_busy(None)
        if entry is None:
            self.statusBar().showMessage("No chip found. Draw a box around a part or adjust the chip mask.")
            return
        if self.find_read_after:
            self.start_read([entry], save_after=self.auto_save_read)
        else:
            self.statusBar().showMessage("Chip box ready · press F5 to read its crop.")

    def analyze(self, *, save_after=False):
        if self.busy:
            return
        if self.workspace.tabs.currentIndex() == LIVE and not self.capture_frame(run_auto=False):
            return
        image = self.workspace.image
        if image is None:
            return
        self.workspace.tabs.setCurrentIndex(INSPECTION)
        entry = self.workspace.current()
        if entry is not None:
            self.start_read([entry], save_after=save_after)
        elif self.preferences["auto_crop"]:
            self.find_chip(read_after=True, save_after=save_after)
        elif min(image.shape[:2]) >= 8:
            h, w = image.shape[:2]
            entry = self.workspace.add_region(RotatedRegion.from_roi((0, 0, w, h)))
            self.start_read([entry], save_after=save_after)
        else:
            self.statusBar().showMessage("Open a larger image to read the marking.")

    def read_pending(self):
        entries = [item for item in self.workspace.entries if not item.confirmed]
        self.start_read(entries)

    def start_read(self, entries, *, save_after=False):
        if self.busy or self.closing or not entries:
            return
        self.workspace.tabs.setCurrentIndex(INSPECTION)
        self.auto_save_read = save_after
        self.read_errors.clear()
        self.workspace.canvas.set_adding(False)
        self.set_busy("read")
        self.worker.read_regions(self.workspace.image, self.workspace.requests(entries), self.preferences)

    def region_ready(self, request, result):
        if not self.closing:
            self.workspace.apply_reading(request, result)

    def region_failed(self, request, message):
        LOGGER.info("Reading %s failed: %s", request.ref, message)
        if not self.closing:
            self.read_errors.append((request.ref, message))
            self.statusBar().showMessage(f"{request.ref} · {message}")

    def readings_finished(self):
        self.set_busy(None)
        if self.closing:
            return
        if self.auto_save_read and self.workspace.dirty:
            self.save_current()
        if self.read_errors:
            ref, error = self.read_errors[-1]
            self.statusBar().showMessage(f"{ref} · {error}")
        elif not self.auto_save_read:
            pending = sum(not item.confirmed for item in self.workspace.entries)
            if pending:
                self.statusBar().showMessage(f"{pending} boxes need review. You can save the inspection at any point.")

    def cancel_analysis(self):
        self.batch.clear()
        if self.busy:
            self.worker.cancel()
            self.statusBar().showMessage("Stopping after the current processing step…")
        if self.datasheet_worker is not None and self.datasheet_worker.isRunning():
            self.datasheet_worker.requestInterruption()

    def analysis_cancelled(self):
        self.set_busy(None)
        if not self.closing:
            self.statusBar().showMessage("Stopped. Completed readings and boxes are available in the inspection.")

    def analysis_failed(self, message):
        LOGGER.warning("Analysis failed: %s", message)
        if self.job == "batch" and not self.closing:
            self.batch_failed += 1
            self.next_batch()
        else:
            self.set_busy(None)
            if not self.closing:
                self.statusBar().showMessage(f"Could not analyze the image. {message}")

    def open_folder(self):
        name = QFileDialog.getExistingDirectory(self, "Choose a folder for batch chip OCR")
        if name:
            self.start_batch(sorted(path for path in Path(name).iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS))

    def start_batch(self, paths):
        if self.busy or not self.maybe_leave():
            return
        self.batch = deque(Path(path) for path in paths)
        if not self.batch:
            self.statusBar().showMessage("No supported images in the selected folder.")
            return
        self.batch_saved = self.batch_failed = 0
        self.last_batch_id = None
        self.set_busy("batch")
        self.next_batch()

    def next_batch(self):
        if self.closing:
            return
        while self.batch:
            path = self.batch.popleft().resolve()
            try:
                pixels = load_image(path)
            except (OSError, ValueError):
                self.batch_failed += 1
                continue
            self.set_source(pixels, str(path))
            self.worker.submit(pixels, str(path), self.preferences)
            return
        self.set_busy(None)
        if self.last_batch_id:
            self._load_scan(self.last_batch_id)
        self.statusBar().showMessage(f"Batch finished · {self.batch_saved} saved · {self.batch_failed} skipped")

    def batch_item_saved(self, record):
        self.batch_saved += 1
        self.last_batch_id = record["id"]
        self.next_batch()

    def batch_item_missing(self):
        self.batch_failed += 1
        self.next_batch()

    def refresh_datasheet(self, force=False):
        entry = self.workspace.current()
        part = entry.part.strip() if entry and entry.kind == "IC" else ""
        key = (self.current_id, entry.ref if entry else "", part)
        if force or key != self.pdf_key:
            self.pdf_key = key
            self.saved_pdf = None
            if key[0] and part:
                self.saved_pdf = self.library.datasheet(key[0], part, component=key[1])
                if self.saved_pdf is None and key[1] == "U1":
                    self.saved_pdf = self.library.datasheet(key[0], part)
        looking = self.datasheet_worker is not None and self.datasheet_worker.isRunning()
        self.workspace.pdf_button.setText("Finding…" if looking else "Open PDF" if self.saved_pdf else "Find PDF")
        self.workspace.pdf_button.setEnabled(bool(part and (self.saved_pdf or entry.confirmed) and not looking))
        self.workspace.site_button.setEnabled(bool(part))
        self.workspace.pdf_button.setToolTip("Confirm the part number, then search AllDataSheet." if part and not entry.confirmed
                                             else "Open the saved PDF or look for the matching AllDataSheet entry.")

    def search_datasheet(self):
        entry = self.workspace.current()
        if entry is None or entry.kind != "IC" or not entry.part.strip():
            return
        self.refresh_datasheet(force=True)
        if self.saved_pdf:
            self.open_pdf(self.saved_pdf["path"])
            return
        if not entry.confirmed or (self.datasheet_worker and self.datasheet_worker.isRunning()):
            return
        scan_id = self.save_current()
        if not scan_id:
            return
        if self.datasheet_worker is not None:
            self.datasheet_worker.deleteLater()
        worker = DatasheetWorker(self.library, scan_id, entry.part.strip(), self, component=entry.ref)
        self.datasheet_worker = worker
        worker.progress.connect(self.statusBar().showMessage)
        worker.completed.connect(self.datasheet_finished)
        worker.failed.connect(self.datasheet_failed)
        worker.finished.connect(self.datasheet_stopped)
        worker.start()
        self.update_actions()

    def datasheet_finished(self, result):
        if self.closing or self.datasheet_worker.was_cancelled:
            return
        self.refresh_datasheet(force=True)
        if result.path is not None:
            self.open_pdf(result.path)
        else:
            QDesktopServices.openUrl(QUrl(result.fallback_url))
            self.statusBar().showMessage(result.message)

    def datasheet_failed(self, message):
        if not self.closing and not self.datasheet_worker.was_cancelled:
            LOGGER.info("Datasheet lookup: %s", message)
            QDesktopServices.openUrl(QUrl(search_url(self.datasheet_worker.part)))
            self.statusBar().showMessage("PDF unavailable. Opened the part search on AllDataSheet.")

    def datasheet_stopped(self):
        if self.datasheet_worker.was_cancelled and not self.closing:
            self.statusBar().showMessage("Datasheet lookup cancelled.")
        self.update_actions()

    def open_pdf(self, path):
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.statusBar().showMessage(f"Opened {path.name}")
        else:
            self.statusBar().showMessage(f"PDF saved at {path}")

    def open_alldatasheet(self):
        entry = self.workspace.current()
        if entry and entry.kind == "IC" and entry.part.strip():
            QDesktopServices.openUrl(QUrl(search_url(entry.part)))

    def show_raw_reading(self):
        entry = self.workspace.current()
        if entry:
            text = entry.reading.text if entry.reading else ""
            if entry.kind == "THT":
                text = " · ".join(color or "?" for color in entry.bands)
            QMessageBox.information(self, f"{entry.ref} · source reading", text or "No text was read in this box.")

    def export_scan(self):
        if self.workspace.image is None:
            return
        destination = QFileDialog.getExistingDirectory(self, "Export inspection to folder")
        if not destination:
            return
        scan_id = self.save_current()
        if scan_id:
            try:
                folder = self.library.export(scan_id, Path(destination))
                self.statusBar().showMessage(f"Exported inspection to {folder}")
            except (OSError, ValueError, sqlite3.Error) as error:
                self.problem(f"Could not export the inspection. {error}")

    def export_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export library CSV", "microscope-inspections.csv", "CSV (*.csv)")
        if path:
            try:
                self.library.export_csv(Path(path))
                self.statusBar().showMessage(f"Exported library to {path}")
            except (OSError, sqlite3.Error) as error:
                self.problem(f"Could not export the library. {error}")

    def open_image_tools(self, checked=False, *, mask=False):
        if self.busy:
            return
        if self.workspace.tabs.currentIndex() == LIVE and not self.capture_frame(run_auto=False):
            return
        if self.workspace.image is None:
            return
        entry = self.workspace.current() if not mask else None
        image = entry.crop(self.workspace.image) if entry else self.workspace.image
        dialog = ImageToolsDialog(image, self.preferences, self, manual_region=entry is not None)
        if dialog.exec() == QDialog.DialogCode.Accepted and self.save_preferences(dialog.values()):
            if dialog.analyze_now:
                if mask:
                    self.find_chip(read_after=True)
                else:
                    self.analyze()
            else:
                self.statusBar().showMessage("Image settings applied. Read the selected crop or find a new chip box.")

    def save_preferences(self, values):
        merged = {**self.preferences, **values}
        try:
            pending = self.settings_path.with_suffix(".pending.json")
            pending.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
            pending.replace(self.settings_path)
        except OSError as error:
            self.problem(f"Could not save settings. {error}")
            self.update_actions()
            return False
        self.preferences = merged
        self.workspace.settings = merged
        self.update_actions()
        return True

    def edit_notes(self):
        if self.workspace.image is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Inspection notes")
        dialog.resize(510, 305)
        layout = QFormLayout(dialog)
        title = QLineEdit(self.workspace.title)
        notes = QPlainTextEdit(self.workspace.notes)
        layout.addRow("Inspection name", title)
        layout.addRow("Board notes", notes)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.workspace.title = title.text().strip()
            self.workspace.notes = notes.toPlainText()
            self.workspace.frame_name.setText(self.workspace.title or Path(self.workspace.source).name)
            self.workspace.mark_dirty()

    def open_settings(self):
        dialog = SettingsDialog(self.preferences, self.library.root, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.values()
            if values["model_mode"] == "Custom trained YOLO" and not Path(values["model_path"]).is_file():
                self.problem("Choose an existing segmentation model file.")
                return
            if self.save_preferences(values):
                self.statusBar().showMessage("Settings saved. Reconnect the camera to apply device or resolution changes.")

    def toggle_camera(self):
        if self.camera is not None and self.camera.isRunning():
            self.camera.requestInterruption()
            self.camera_action.setEnabled(False)
            return
        if self.camera is not None:
            self.camera.deleteLater()
        source = self.preferences["camera_source"]
        source = int(source) if str(source).isdigit() else source
        width, height = (int(value.strip()) for value in self.preferences["resolution"].split("×"))
        self.camera = CameraWorker(source, width, height, self)
        self.camera.frame_ready.connect(self.receive_frame)
        self.camera.status.connect(self.statusBar().showMessage)
        self.camera.failed.connect(self.camera_failed)
        self.camera.finished.connect(self.camera_stopped)
        self.camera_action.setText("Disconnect")
        self.camera_badge.setText("Connecting")
        self.camera.start()
        self.workspace.tabs.setCurrentIndex(LIVE)

    def receive_frame(self, frame):
        if self.closing:
            return
        first = self.latest_frame is None
        self.latest_frame = frame
        self.workspace.live_view.set_image(frame, reset=False)
        self.camera_badge.setText(f"Live · {frame.shape[1]} × {frame.shape[0]}")
        if first:
            self.update_actions()

    def camera_failed(self, message):
        if not self.closing:
            self.statusBar().showMessage(message)

    def camera_stopped(self):
        self.latest_frame = None
        self.camera_badge.setText("Camera off")
        self.camera_action.setText("Camera")
        self.workspace.live_view.clear_image()
        self.update_actions()

    def capture_frame(self, checked=False, *, run_auto=True):
        if self.latest_frame is None or self.busy or not self.maybe_leave():
            return False
        name = f"Capture {datetime.now().astimezone():%Y-%m-%d %H-%M-%S}"
        self.set_source(self.latest_frame.copy(), name)
        if run_auto:
            auto = self.preferences["auto_analyze_capture"]
            if self.preferences["auto_crop"]:
                self.find_chip(read_after=auto, save_after=auto)
            elif auto:
                self.analyze(save_after=True)
            else:
                self.statusBar().showMessage("Frame captured · draw boxes or press F5 to read the full frame.")
        return True

    def quick_start(self):
        QMessageBox.information(self, "Inspect a board",
            "Open a photo or connect the camera and press Space to capture.\n\n"
            "Choose IC, THT or SMD in the Add box menu. Press R to draw another box. Drag a box to move it, "
            "drag a corner to resize it, and drag the round handle to rotate it. Hold Shift to snap rotation.\n\n"
            "Press F5 to read the selected crop or use Read pending boxes. Check the marking or band colors and click Confirm. "
            "Use Mark unread for an unfinished part.\n\n"
            "Save with Ctrl+S to resume later. Export includes the annotated photo, component crops, and a CSV. "
            "A confirmed IC can open its PDF or the matching AllDataSheet page.")

    def problem(self, message):
        self.statusBar().showMessage(message)
        QMessageBox.warning(self, "Microscope OCR", message)

    def dragEnterEvent(self, event):
        if not self.busy and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        self.import_images([path for path in paths if path.suffix.lower() in IMAGE_EXTENSIONS])

    def closeEvent(self, event):
        if not self.closing:
            if not self.maybe_leave():
                event.ignore()
                return
            self.closing = True
            self.batch.clear()
            self.worker.stop()
            if self.camera is not None:
                self.camera.requestInterruption()
            if self.datasheet_worker is not None:
                self.datasheet_worker.requestInterruption()
        if any(thread and thread.isRunning() for thread in (self.worker, self.camera, self.datasheet_worker)):
            self.statusBar().showMessage("Closing after the current processing step…")
            event.ignore()
            QTimer.singleShot(120, self.close)
            return
        self.window_settings.setValue("geometry", self.saveGeometry())
        self.window_settings.setValue("workbench", self.saveState())
        event.accept()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Microscope OCR desktop workbench")
    parser.add_argument("--data-dir", type=Path, default=default_data_directory(), help="Local library and settings directory")
    parser.add_argument("--image", type=Path, help="Open a photo at startup")
    args = parser.parse_args(argv)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(args.data_dir / "app.log", maxBytes=1_000_000, backupCount=2)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    app = create_application(sys.argv[:1])
    try:
        window = MainWindow(args.data_dir)
    except Exception as error:
        LOGGER.exception("Application startup failed")
        QMessageBox.critical(None, "Cannot open workspace", str(error))
        return 1
    window.show()
    if args.image:
        QTimer.singleShot(0, lambda: window.load_source(args.image))
    return app.exec()
