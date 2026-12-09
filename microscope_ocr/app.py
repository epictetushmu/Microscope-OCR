"""Daily-use desktop capture, inspection, and local scan library."""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import shutil
import sqlite3
import sys

import cv2
from PyQt6.QtCore import QLibraryInfo, QSettings, QSize, Qt, QTimer, QUrl
from PyQt6.QtGui import QAction, QDesktopServices, QIcon, QKeySequence
from PyQt6.QtWidgets import (
    QApplication, QAbstractSpinBox, QComboBox, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QSplitter,
    QTabWidget, QVBoxLayout, QWidget,
)

from chip_pipeline import IMAGE_EXTENSIONS, ROOT, load_image
from .storage import ScanLibrary
from .datasheets import search_url
from .image_tools import ImageToolsDialog
from .resistor_tools import ResistorToolsDialog
from .theme import STYLE
from .widgets import DEFAULT_SETTINGS, ImageView, SettingsDialog
from .workers import AnalysisWorker, CameraWorker, DatasheetWorker

LOGGER = logging.getLogger("microscope_ocr")


def default_data_directory() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "microscope-ocr"


def create_application(argv=None):
    # opencv-python sets a Qt5 plugin directory at import time. PyQt6 needs its
    # own plugins; otherwise an ordinary desktop launch aborts before showing UI.
    override = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", "")
    if "cv2" in override:
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)
    if "cv2" in os.environ.get("QT_QPA_FONTDIR", ""):
        os.environ.pop("QT_QPA_FONTDIR")
    app = QApplication.instance() or QApplication(argv or [])
    app.setApplicationName("Microscope OCR")
    app.setOrganizationName("MicroscopeOCR")
    app.setDesktopFileName("microscope-ocr")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    app.setWindowIcon(QIcon(str(ROOT / "assets" / "icon.svg")))
    return app


def heading(text, name="eyebrow"):
    widget = QLabel(text)
    widget.setObjectName(name)
    return widget


class MainWindow(QMainWindow):
    def __init__(self, data_directory=None):
        super().__init__()
        self.library = ScanLibrary(data_directory or default_data_directory())
        self.settings_path = self.library.root / "settings.json"
        self.preferences = dict(DEFAULT_SETTINGS)
        settings_warning = ""
        if self.settings_path.exists():
            try:
                self.preferences.update(json.loads(self.settings_path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                settings_warning = "Settings could not be read; using defaults. Save Settings to repair the file."
        self.window_settings = QSettings(str(self.library.root / "window.ini"), QSettings.Format.IniFormat)
        self.source_image = None
        self.source_name = ""
        self.latest_frame = None
        self.current_id = None
        self.camera = None
        self.datasheet_worker = None
        self.saved_pdf = None
        self.pdf_key = None
        self.busy = False
        self.detection_preview = None
        self.job_kind = None
        self.resistor_dialog = None
        self.resistor_dialog_pending = False
        self.current_component_type = "chip"
        self.loading_record = False
        self.dirty = False
        self.batch = deque()
        self.batch_active = False
        self.batch_saved = 0
        self.batch_failed = 0
        self.closing = False
        self.setWindowTitle("Microscope OCR")
        self.resize(1440, 900)
        self.setMinimumSize(1080, 720)
        self.setAcceptDrops(True)
        self._build_ui()
        self._build_menu()
        self.autosave = QTimer(self)
        self.autosave.setSingleShot(True)
        self.autosave.setInterval(600)
        self.autosave.timeout.connect(self.save_changes)
        self.search_timer = QTimer(self)
        self.search_timer.setSingleShot(True)
        self.search_timer.setInterval(180)
        self.search_timer.timeout.connect(self.refresh_history)
        self.search.textChanged.connect(lambda: self.search_timer.start())
        self.worker = AnalysisWorker(self.library, self)
        self.worker.progress.connect(self.report_progress)
        self.worker.completed.connect(self.analysis_finished)
        self.worker.failed.connect(self.analysis_failed)
        self.worker.cancelled.connect(self.analysis_cancelled)
        self.worker.detection_ready.connect(self.show_detection_preview)
        self.worker.detection_finished.connect(self.detection_finished)
        self.worker.detection_missing.connect(self.no_chip_found)
        self.worker.start()
        QApplication.instance().focusChanged.connect(self.focus_changed)
        self.refresh_history()
        geometry = self.window_settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
        state = self.window_settings.value("splitter")
        if state:
            self.splitter.restoreState(state)
        self.update_actions()
        if not shutil.which("tesseract"):
            self.statusBar().showMessage("Tesseract is missing. Install tesseract-ocr before analyzing images.")
        elif settings_warning:
            self.statusBar().showMessage(settings_warning)
        else:
            self.statusBar().showMessage("Ready · Open an image or connect your microscope")

    def _build_ui(self):
        shell = QWidget()
        root = QVBoxLayout(shell)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        header = QHBoxLayout()
        header.setContentsMargins(22, 16, 22, 16)
        title_box = QVBoxLayout()
        title_box.setSpacing(3)
        title_box.addWidget(heading("Microscope OCR", "appTitle"))
        title_box.addWidget(heading("Component inspection workspace", "muted"))
        header.addLayout(title_box)
        header.addStretch()
        self.camera_badge = heading("CAMERA OFF", "badge")
        header.addWidget(self.camera_badge)
        self.open_button = QPushButton("Open image…")
        self.open_button.clicked.connect(self.open_images)
        header.addWidget(self.open_button)
        self.analyze_button = QPushButton("Analyze  ·  F5")
        self.analyze_button.setProperty("primary", True)
        self.analyze_button.clicked.connect(self.analyze)
        header.addWidget(self.analyze_button)
        root.addLayout(header)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(self.splitter, 1)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setMinimumWidth(220)
        sidebar.setMaximumWidth(360)
        left = QVBoxLayout(sidebar)
        left.setContentsMargins(16, 20, 16, 16)
        left.setSpacing(12)
        left.addWidget(heading("INSPECTION MODE"))
        self.inspection_mode = QComboBox()
        self.inspection_mode.addItem("Chip · OCR + datasheet", "chip")
        self.inspection_mode.addItem("Resistor · box to decode", "resistor")
        self.inspection_mode.setCurrentIndex(1 if self.preferences.get("inspection_mode") == "resistor" else 0)
        self.inspection_mode.currentIndexChanged.connect(self.change_inspection_mode)
        left.addWidget(self.inspection_mode)
        left.addWidget(heading("CAPTURE"))
        self.camera_button = QPushButton("Connect microscope")
        self.camera_button.clicked.connect(self.toggle_camera)
        left.addWidget(self.camera_button)
        self.capture_button = QPushButton("Capture frame  ·  Space")
        self.capture_button.clicked.connect(self.capture_frame)
        left.addWidget(self.capture_button)
        self.capture_auto_button = QPushButton()
        self.capture_auto_button.setCheckable(True)
        self.capture_auto_button.setToolTip("AUTO: show the chip box, then read text. MANUAL: show the box and pause before OCR; F5 reads it.")
        self.capture_auto_button.toggled.connect(self.toggle_capture_auto)
        left.addWidget(self.capture_auto_button)
        self.detection_button = QPushButton()
        self.detection_button.setCheckable(True)
        self.detection_button.setToolTip("ON: locate and crop a chip. OFF: read the full frame. A drawn region always takes priority.")
        self.detection_button.toggled.connect(self.toggle_detection)
        left.addWidget(self.detection_button)
        self.capture_hint = heading("", "muted")
        self.capture_hint.setWordWrap(True)
        left.addWidget(self.capture_hint)
        self.camera_description = heading("USB cameras are configured in Settings.", "muted")
        self.camera_description.setWordWrap(True)
        left.addWidget(self.camera_description)
        left.addSpacing(12)
        library_heading = QHBoxLayout()
        library_heading.addWidget(heading("SCAN LIBRARY"))
        library_heading.addStretch()
        self.library_count = heading("0", "muted")
        library_heading.addWidget(self.library_count)
        left.addLayout(library_heading)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search parts, markings, notes…")
        self.search.setClearButtonEnabled(True)
        left.addWidget(self.search)
        self.history = QListWidget()
        self.history.setWordWrap(True)
        self.history.itemClicked.connect(lambda item: self.show_scan(item.data(Qt.ItemDataRole.UserRole)))
        self.history.itemActivated.connect(lambda item: self.show_scan(item.data(Qt.ItemDataRole.UserRole)))
        left.addWidget(self.history, 1)
        self.empty_history = heading("Scans save here automatically.\nYour original images stay intact.", "muted")
        self.empty_history.setWordWrap(True)
        left.addWidget(self.empty_history)
        self.export_csv_button = QPushButton("Export library CSV…")
        self.export_csv_button.clicked.connect(self.export_csv)
        left.addWidget(self.export_csv_button)
        settings_button = QPushButton("Settings")
        settings_button.clicked.connect(self.open_settings)
        left.addWidget(settings_button)
        self.splitter.addWidget(sidebar)

        workspace = QWidget()
        center = QVBoxLayout(workspace)
        center.setContentsMargins(16, 8, 16, 16)
        center.setSpacing(10)
        self.source_label = heading("YOUR WORKBENCH", "eyebrow")
        center.addWidget(self.source_label)
        view_tools = QHBoxLayout()
        self.region_button = QPushButton("Select region  ·  R")
        self.region_button.setCheckable(True)
        self.region_button.toggled.connect(self.toggle_region)
        view_tools.addWidget(self.region_button)
        self.clear_region_button = QPushButton("Clear region")
        self.clear_region_button.clicked.connect(self.clear_region)
        view_tools.addWidget(self.clear_region_button)
        self.image_tools_button = QPushButton("Adjust image / mask…")
        self.image_tools_button.clicked.connect(self.open_image_tools)
        view_tools.addWidget(self.image_tools_button)
        view_tools.addStretch()
        fit = QPushButton("Fit")
        fit.clicked.connect(lambda: self.active_view().fit_image())
        view_tools.addWidget(fit)
        actual = QPushButton("100%")
        actual.clicked.connect(lambda: self.active_view().actual_size())
        view_tools.addWidget(actual)
        center.addLayout(view_tools)
        self.tabs = QTabWidget()
        self.live_view = ImageView("Connect your microscope to see the live feed.\nCapture a frame when the marking is in focus.")
        self.inspection_view = ImageView("A closer look starts here.\nOpen a component photo or capture a microscope frame.\n\nScroll to zoom · Drag to pan · R to select a region")
        self.original_view = ImageView("The untouched source image will appear here.")
        self.tabs.addTab(self.inspection_view, "Inspection")
        self.tabs.addTab(self.original_view, "Original")
        self.tabs.addTab(self.live_view, "Live camera")
        self.tabs.currentChanged.connect(self.update_actions)
        self.inspection_view.region_changed.connect(self.region_changed)
        center.addWidget(self.tabs, 5)
        crop_header = QHBoxLayout()
        crop_header.addWidget(heading("MARKING DETAIL"))
        crop_header.addStretch()
        self.crop_status = heading("Straightened crop and OCR input", "muted")
        crop_header.addWidget(self.crop_status)
        center.addLayout(crop_header)
        self.crop_tabs = QTabWidget()
        self.crop_view = ImageView("The selected component will appear here after analysis.")
        self.processed_view = ImageView("The image used to read the marking.")
        self.crop_tabs.addTab(self.crop_view, "Component crop")
        self.crop_tabs.addTab(self.processed_view, "OCR input")
        center.addWidget(self.crop_tabs, 2)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        center.addWidget(self.progress)
        self.splitter.addWidget(workspace)

        inspector = QFrame()
        inspector.setObjectName("inspector")
        inspector.setMinimumWidth(285)
        inspector.setMaximumWidth(430)
        right = QVBoxLayout(inspector)
        right.setContentsMargins(16, 20, 16, 16)
        right.setSpacing(8)
        right.addWidget(heading("Component details", "sectionTitle"))
        self.result_status = heading("No scan selected", "muted")
        self.result_status.setWordWrap(True)
        right.addWidget(self.result_status)
        right.addSpacing(8)
        self.part_heading = heading("PART NUMBER")
        right.addWidget(self.part_heading)
        self.part = QLineEdit()
        self.part.setPlaceholderText("Confirm or enter the part number")
        right.addWidget(self.part)
        self.candidates = heading("OCR suggestions will appear here.", "muted")
        self.candidates.setWordWrap(True)
        right.addWidget(self.candidates)
        self.edit_resistor_button = QPushButton("Edit resistor decoding…")
        self.edit_resistor_button.clicked.connect(lambda: self.open_resistor_tools(use_saved=True))
        self.edit_resistor_button.hide()
        right.addWidget(self.edit_resistor_button)
        self.alternatives = QComboBox()
        self.alternatives.addItem("Choose an alternate reading…", "")
        self.alternatives.currentIndexChanged.connect(self.choose_alternative)
        right.addWidget(self.alternatives)
        self.details_tabs = QTabWidget()
        reading_page = QWidget()
        reading_layout = QVBoxLayout(reading_page)
        reading_layout.setContentsMargins(8, 8, 8, 8)
        self.markings = QPlainTextEdit()
        self.markings.setPlaceholderText("Recognized markings appear here.\nCorrect misread letters and digits.")
        self.markings.setMinimumHeight(110)
        reading_layout.addWidget(self.markings, 1)
        copy_row = QHBoxLayout()
        self.copy_button = QPushButton("Copy text")
        self.copy_button.clicked.connect(lambda: QApplication.clipboard().setText(self.markings.toPlainText()))
        self.raw_button = QPushButton("Raw reading")
        self.raw_button.clicked.connect(self.show_raw_reading)
        copy_row.addWidget(self.copy_button)
        copy_row.addWidget(self.raw_button)
        reading_layout.addLayout(copy_row)
        self.details_tabs.addTab(reading_page, "Markings")
        notes_page = QWidget()
        notes_layout = QVBoxLayout(notes_page)
        notes_layout.setContentsMargins(8, 8, 8, 8)
        self.notes = QPlainTextEdit()
        self.notes.setPlaceholderText("Board reference, fault, measurements…")
        self.notes.setMinimumHeight(110)
        notes_layout.addWidget(self.notes)
        self.details_tabs.addTab(notes_page, "Notes")
        right.addWidget(self.details_tabs, 1)
        self.save_state = heading("Changes save automatically", "muted")
        right.addWidget(self.save_state)
        save_row = QHBoxLayout()
        self.save_button = QPushButton("Save changes")
        self.save_button.setToolTip("Save corrections · Ctrl+S")
        self.save_button.clicked.connect(self.save_changes)
        save_row.addWidget(self.save_button)
        self.export_button = QPushButton("Export…")
        self.export_button.clicked.connect(self.export_scan)
        save_row.addWidget(self.export_button)
        right.addLayout(save_row)
        datasheet_row = QHBoxLayout()
        self.search_datasheet_button = QPushButton("Find PDF")
        self.search_datasheet_button.setToolTip("Search AllDataSheet and download the PDF; open its matching page if a browser check is required")
        self.search_datasheet_button.clicked.connect(self.search_datasheet)
        datasheet_row.addWidget(self.search_datasheet_button)
        self.open_pdf_button = QPushButton("Open PDF")
        self.open_pdf_button.clicked.connect(self.open_saved_pdf)
        datasheet_row.addWidget(self.open_pdf_button)
        right.addLayout(datasheet_row)
        self.alldatasheet_button = QPushButton("Open AllDataSheet directly ↗")
        self.alldatasheet_button.setStyleSheet("QPushButton { background: transparent; border: none; color: #86e5c4; padding: 3px; text-align: left; } QPushButton:disabled { color: #65758c; }")
        self.alldatasheet_button.clicked.connect(self.open_alldatasheet)
        right.addWidget(self.alldatasheet_button)
        self.datasheet_status = heading("Source: AllDataSheet · review the part number first.", "muted")
        self.datasheet_status.setWordWrap(True)
        right.addWidget(self.datasheet_status)
        note = heading("Confirm the marking against the component. OCR suggestions do not verify a part match.", "muted")
        note.setWordWrap(True)
        right.addWidget(note)
        self.splitter.addWidget(inspector)
        self.splitter.setSizes([250, 850, 330])
        self.splitter.setStretchFactor(1, 1)
        self.setCentralWidget(shell)
        self.cancel_button = QPushButton("Cancel scan")
        self.cancel_button.clicked.connect(self.cancel_analysis)
        self.cancel_button.hide()
        self.statusBar().addPermanentWidget(self.cancel_button)
        for field in (self.part, self.markings, self.notes):
            field.textChanged.connect(self.mark_dirty)

    def _build_menu(self):
        file_menu = self.menuBar().addMenu("File")
        self.open_action = QAction("Open images…", self)
        self.open_action.setShortcut(QKeySequence.StandardKey.Open)
        self.open_action.triggered.connect(self.open_images)
        file_menu.addAction(self.open_action)
        self.batch_action = QAction("Analyze folder…", self)
        self.batch_action.triggered.connect(self.open_folder)
        file_menu.addAction(self.batch_action)
        action = QAction("Save corrections", self)
        action.setShortcut(QKeySequence.StandardKey.Save)
        action.triggered.connect(self.save_changes)
        file_menu.addAction(action)
        file_menu.addSeparator()
        action = QAction("Open library folder", self)
        action.triggered.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.library.root))))
        file_menu.addAction(action)
        action = QAction("Quit", self)
        action.setShortcut(QKeySequence.StandardKey.Quit)
        action.triggered.connect(self.close)
        file_menu.addAction(action)
        inspect_menu = self.menuBar().addMenu("Inspect")
        self.analyze_action = QAction("Analyze", self)
        self.analyze_action.setShortcut(QKeySequence("F5"))
        self.analyze_action.triggered.connect(self.analyze)
        inspect_menu.addAction(self.analyze_action)
        self.capture_action = QAction("Capture frame", self)
        self.capture_action.setShortcut(QKeySequence("Space"))
        self.capture_action.triggered.connect(self.capture_frame)
        inspect_menu.addAction(self.capture_action)
        self.region_action = QAction("Select region", self)
        self.region_action.setShortcut(QKeySequence("R"))
        self.region_action.triggered.connect(lambda: self.region_button.toggle())
        inspect_menu.addAction(self.region_action)
        self.image_tools_action = QAction("Image tools…", self)
        self.image_tools_action.setShortcut(QKeySequence("Ctrl+I"))
        self.image_tools_action.triggered.connect(self.open_image_tools)
        inspect_menu.addAction(self.image_tools_action)
        action = QAction("Cancel analysis", self)
        action.setShortcut(QKeySequence("Escape"))
        action.triggered.connect(self.cancel_analysis)
        inspect_menu.addAction(action)
        help_menu = self.menuBar().addMenu("Help")
        action = QAction("Quick start", self)
        action.triggered.connect(self.quick_start)
        help_menu.addAction(action)

    def active_view(self):
        return (self.inspection_view, self.original_view, self.live_view)[self.tabs.currentIndex()]

    def update_actions(self, *_):
        self.sync_capture_controls()
        resistor = self.resistor_mode()
        has_source = self.source_image is not None
        live = self.tabs.currentIndex() == 2
        can_analyze = self.latest_frame is not None if live else has_source
        self.analyze_button.setEnabled(can_analyze and not self.busy and (resistor or bool(shutil.which("tesseract"))))
        self.analyze_action.setEnabled(self.analyze_button.isEnabled())
        self.capture_button.setEnabled(self.latest_frame is not None and not self.busy)
        self.inspection_mode.setEnabled(not self.busy)
        self.capture_auto_button.setEnabled(not self.busy and not resistor)
        self.detection_button.setEnabled(not self.busy and not resistor)
        editing = isinstance(QApplication.focusWidget(), (QLineEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox))
        self.capture_action.setEnabled(self.capture_button.isEnabled() and not editing)
        self.open_button.setEnabled(not self.busy)
        self.open_action.setEnabled(not self.busy)
        self.batch_action.setEnabled(not self.busy and not resistor)
        self.history.setEnabled(not self.busy)
        self.region_button.setEnabled((has_source or self.latest_frame is not None) and not self.busy)
        self.region_action.setEnabled(self.region_button.isEnabled() and not editing)
        self.image_tools_button.setEnabled((has_source or self.latest_frame is not None) and not self.busy)
        self.image_tools_action.setEnabled(self.image_tools_button.isEnabled())
        self.clear_region_button.setEnabled(self.inspection_view.region is not None and not self.busy)
        if self.busy:
            self.analyze_button.setText("Finding chip…" if self.job_kind == "preview" else "Processing…")
        elif resistor:
            self.analyze_button.setText("Decode resistor · F5" if self.inspection_view.region is not None else "Box resistor · F5")
        elif self.inspection_view.region is not None and not live:
            self.analyze_button.setText("Read selection · F5")
        elif self.preferences.get("auto_crop", True):
            found = self.detection_preview is not None and self.detection_preview.mask is not None
            self.analyze_button.setText("Read chip text · F5" if found else "Detect + read · F5")
        else:
            self.analyze_button.setText("Read full frame · F5")
        has_record = self.current_id is not None and not self.busy
        self.edit_resistor_button.setEnabled(has_record)
        self.edit_resistor_button.setVisible(self.current_component_type == "resistor" and self.current_id is not None)
        for widget in (self.part, self.markings, self.notes, self.save_button,
                       self.copy_button, self.raw_button, self.export_button, self.alternatives):
            widget.setEnabled(has_record)
        looking = self.datasheet_worker is not None and self.datasheet_worker.isRunning()
        chip_record = self.current_component_type != "resistor"
        self.search_datasheet_button.setEnabled(has_record and chip_record and bool(self.part.text().strip()) and not looking)
        self.open_pdf_button.setEnabled(has_record and self.saved_pdf is not None)
        self.alldatasheet_button.setEnabled(has_record and chip_record and bool(self.part.text().strip()))
        self.export_csv_button.setEnabled(int(self.library_count.text() or "0") > 0)

    def focus_changed(self, *_):
        self.update_actions()

    def sync_capture_controls(self):
        auto = self.preferences.get("auto_analyze_capture", False)
        detect = self.preferences.get("auto_crop", True)
        for button, checked, text in (
            (self.capture_auto_button, auto, f"After capture: {'AUTO' if auto else 'MANUAL'}"),
            (self.detection_button, detect, f"Find chip: {'ON' if detect else 'OFF'}"),
        ):
            button.blockSignals(True)
            button.setChecked(checked)
            button.setText(text)
            button.blockSignals(False)
        self.capture_button.setText("Capture + analyze · Space" if auto else "Capture frame · Space")
        if self.resistor_mode():
            self.capture_button.setText("Capture + box resistor · Space")
            self.capture_hint.setText("Capture → box the resistor body.\nChoose THT colors or SMD code.")
            return
        selected = self.inspection_view.region is not None
        step = "Read the selected region" if selected else "Find chip → crop → read text" if detect else "Read the full frame"
        if detect and not auto:
            self.capture_hint.setText("Capture → show chip box.\nPress F5 to read its text.")
        else:
            self.capture_hint.setText(f"{step}.\n" + ("Starts when you capture." if auto else "Capture first, then press F5."))

    def toggle_capture_auto(self, enabled):
        if self.save_preferences({"auto_analyze_capture": enabled}):
            self.statusBar().showMessage("Capture shows the chip box, then reads its text" if enabled else "Capture shows the chip box and pauses; F5 reads its text")
        else:
            self.sync_capture_controls()

    def resistor_mode(self):
        return self.preferences.get("inspection_mode", "chip") == "resistor"

    def change_inspection_mode(self):
        mode = self.inspection_mode.currentData()
        if not self.save_preferences({"inspection_mode": mode}):
            self.inspection_mode.blockSignals(True)
            self.inspection_mode.setCurrentIndex(1 if self.resistor_mode() else 0)
            self.inspection_mode.blockSignals(False)
            return
        if mode == "resistor":
            if self.source_image is not None or self.latest_frame is not None:
                self.region_button.setChecked(True)
            self.statusBar().showMessage("Resistor mode · box the body, then choose THT color bands or an SMD printed code")
        else:
            self.region_button.setChecked(False)
            self.statusBar().showMessage("Chip mode · F5 detects and reads the chip marking")

    def toggle_detection(self, enabled):
        if self.save_preferences({"auto_crop": enabled}):
            self.statusBar().showMessage("Chip detection ON: locate and crop before OCR" if enabled else "Chip detection OFF: read the full image or your selected region")
        else:
            self.sync_capture_controls()

    def set_busy(self, busy):
        self.busy = busy
        self.progress.setVisible(busy)
        self.cancel_button.setVisible(busy)
        self.update_actions()

    def open_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Open component photographs", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.avif)")
        self.import_images(paths)

    def import_images(self, paths):
        if self.busy or not paths:
            return
        if len(paths) == 1:
            self.load_source(Path(paths[0]))
        else:
            self.start_batch(paths)

    def start_batch(self, paths):
        if self.busy or not self.save_changes():
            return
        if self.resistor_mode():
            paths = list(paths)
            if paths:
                self.load_source(Path(paths[0]))
                self.statusBar().showMessage("Resistor mode works on a boxed region. Opened the first image; box a resistor to decode it.")
            return
        self.batch = deque(Path(path) for path in paths)
        self.batch_active = True
        self.batch_saved = self.batch_failed = 0
        self.next_batch()

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Analyze all images in a folder")
        if folder:
            paths = sorted(path for path in Path(folder).iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
            if not paths:
                self.problem("No supported images in this folder.")
                return
            self.start_batch(paths)

    def load_source(self, path):
        if not self.save_changes():
            return False
        try:
            image = load_image(path)
        except (OSError, ValueError) as error:
            if self.batch_active:
                self.batch_failed += 1
                LOGGER.warning("Batch image %s: %s", path, error)
            else:
                self.problem(f"Cannot open {path.name}: {error}")
            return False
        self.set_source(image, str(path.resolve()))
        return True

    def set_source(self, image, name):
        self.detection_preview = None
        self.current_component_type = "chip"
        self.part_heading.setText("PART NUMBER")
        self.part.setReadOnly(False)
        self.raw_button.setText("Raw reading")
        self.source_image, self.source_name, self.current_id = image.copy(), name, None
        self.loading_record = True
        self.part.clear()
        self.markings.clear()
        self.notes.clear()
        self.loading_record = False
        self.dirty = False
        self.inspection_view.set_image(image)
        self.original_view.set_image(image)
        self.crop_view.clear_image()
        self.processed_view.clear_image()
        self.crop_tabs.setCurrentIndex(0)
        self.crop_status.setText("Chip preview appears as soon as detection finishes")
        self.region_button.setChecked(False)
        self.tabs.setCurrentIndex(0)
        self.source_label.setText(f"{Path(name).name}  ·  {image.shape[1]} × {image.shape[0]}")
        self.result_status.setText("Ready for analysis")
        self.candidates.setText("Confirm the suggested part number after analysis.")
        self.alternatives.blockSignals(True)
        self.alternatives.clear()
        self.alternatives.addItem("Choose an alternate reading…", "")
        self.alternatives.blockSignals(False)
        self.alternatives.setVisible(True)
        self.save_state.setText("This image will save when analyzed")
        self.refresh_datasheet()
        self.statusBar().showMessage("Image ready · F5 to analyze, or R to select a marking region")
        self.update_actions()
        if self.resistor_mode():
            self.region_button.setChecked(True)
            self.result_status.setText("Resistor mode · box the resistor body")
            self.crop_status.setText("Choose THT colors or SMD code after drawing the box")

    def analyze(self):
        if self.busy or not self.save_changes():
            return
        if self.tabs.currentIndex() == 2:
            if self.latest_frame is None:
                return
            if not self.capture_frame(run_auto=False):
                return
        if self.source_image is None:
            return
        if self.resistor_mode():
            if self.inspection_view.region is None:
                self.region_button.setChecked(True)
                self.statusBar().showMessage("Draw a box around the resistor body to open the THT / SMD decoder")
            else:
                self.open_resistor_tools()
            return
        self.job_kind = "analysis"
        self.set_busy(True)
        self.worker.submit(self.source_image, self.source_name, self.preferences, self.inspection_view.region)

    def detect_captured_frame(self):
        if self.busy or self.source_image is None:
            return
        self.job_kind = "preview"
        self.result_status.setText("Finding the chip boundary…")
        self.set_busy(True)
        self.worker.submit(self.source_image, self.source_name, self.preferences, preview_only=True)

    def show_detection_preview(self, preview):
        if self.closing or not self.busy:
            return
        self.detection_preview = preview
        # Publish this before Tesseract starts; keep the source and manual ROI.
        self.inspection_view.set_image(preview.annotated, reset=False)
        if preview.detection_requested and preview.mask is None:
            self.crop_view.clear_image()
        else:
            self.crop_view.set_image(preview.crop)
        self.crop_tabs.setCurrentIndex(0)
        self.tabs.setCurrentIndex(0)
        if preview.mask is not None:
            self.crop_status.setText(f"CHIP FOUND · {preview.crop.shape[1]} × {preview.crop.shape[0]} · {preview.elapsed:.1f}s")
            self.result_status.setText("Chip found · box shown\n" +
                                       ("Paused before OCR" if self.job_kind == "preview" else "Reading the chip marking…"))
        elif preview.detection_requested:
            self.crop_status.setText("NO CHIP FOUND · select a region or adjust the mask")
            self.result_status.setText("No chip boundary found · OCR paused")
        elif "roi" in preview.metadata:
            self.crop_status.setText("Selected region · reading this area")
            self.result_status.setText("Reading your selected region…")
        else:
            self.crop_status.setText("Full frame · chip detection is OFF")
            self.result_status.setText("Reading full frame · detection OFF")

    def detection_finished(self):
        self.set_busy(False)
        preview = self.detection_preview
        if preview is not None and preview.detection_requested and preview.mask is None:
            self.no_chip_found()
        else:
            self.result_status.setText("Chip found · box shown\nPress F5 to read the marking")
            self.save_state.setText("Detection preview · not saved until text is read")
            self.statusBar().showMessage("Chip box is ready · adjust the mask or press F5 to read the marking")

    def no_chip_found(self):
        self.set_busy(False)
        self.result_status.setText("NO CHIP FOUND\nDraw a region or adjust the mask to continue.")
        self.save_state.setText("No new inspection saved")
        self.statusBar().showMessage("No chip found. Select a region, adjust the mask, or switch Find chip OFF to read the full frame.")
        if self.batch_active:
            self.batch_failed += 1
            QTimer.singleShot(100, self.next_batch)

    def report_progress(self, text):
        pending = f" · {len(self.batch)} queued" if self.batch else ""
        self.statusBar().showMessage(text + pending)

    def analysis_finished(self, record):
        self.set_busy(False)
        self.refresh_history()
        self.show_scan(record["id"])
        self.statusBar().showMessage(f"Inspection saved · {record['elapsed']:.1f}s · {record['method']}")
        if self.batch_active:
            self.batch_saved += 1
            QTimer.singleShot(100, self.next_batch)

    def analysis_failed(self, message):
        LOGGER.error("Analysis failed: %s", message)
        self.set_busy(False)
        self.result_status.setText("Reading failed · detected chip preview kept" if self.detection_preview is not None
                                   and self.detection_preview.mask is not None else "Analysis failed")
        if self.batch_active:
            self.batch_failed += 1
            self.statusBar().showMessage(f"Skipped image: {message}")
            QTimer.singleShot(100, self.next_batch)
        else:
            self.problem(f"Analysis failed: {message}")

    def analysis_cancelled(self):
        self.batch.clear()
        self.batch_active = False
        self.set_busy(False)
        if self.detection_preview is not None and self.detection_preview.mask is not None:
            self.result_status.setText("Paused · chip box kept\nF5 starts reading again")
        self.statusBar().showMessage(f"Analysis cancelled · {self.batch_saved} earlier batch inspection(s) kept")

    def cancel_analysis(self):
        self.batch.clear()
        if self.busy:
            self.worker.cancel()
            self.statusBar().showMessage("Cancelling after the current processing step…")
        if self.datasheet_worker is not None and self.datasheet_worker.isRunning():
            self.datasheet_worker.requestInterruption()
            self.statusBar().showMessage("Cancelling datasheet lookup…")

    def next_batch(self):
        if self.busy or self.closing:
            return
        while self.batch:
            path = self.batch.popleft()
            if self.load_source(path):
                self.analyze()
                return
        if self.batch_active:
            self.batch_active = False
            self.statusBar().showMessage(f"Batch complete · {self.batch_saved} inspection(s) saved · {self.batch_failed} image(s) failed")

    def refresh_history(self):
        selected = self.current_id
        self.history.clear()
        rows = self.library.list(self.search.text())
        for record in rows:
            date = datetime.fromisoformat(record["created"]).astimezone().strftime("%d %b · %H:%M")
            title = record["part"] or "Unidentified component"
            method = record["method"]
            detail = ("THT · confirmed" if method.startswith("THT resistor") else
                      "SMD · confirmed" if method.startswith("SMD resistor") else f"{record['confidence']:.0f}% OCR")
            item = QListWidgetItem(f"{title}\n{date}  ·  {detail}")
            item.setData(Qt.ItemDataRole.UserRole, record["id"])
            item.setToolTip(f"{record['source']}\n{record['text']}")
            self.history.addItem(item)
            if record["id"] == selected:
                self.history.setCurrentItem(item)
        total = self.library.count()
        self.library_count.setText(str(total))
        self.empty_history.setVisible(not rows)
        self.empty_history.setText("No matching scans." if self.search.text() else "Scans save here automatically.\nYour original images stay intact.")
        self.export_csv_button.setEnabled(total > 0)

    def show_scan(self, scan_id):
        if not self.save_changes():
            return
        self.detection_preview = None
        try:
            record = self.library.get(scan_id)
            details = self.library.details(scan_id)
            directory = self.library.directory(scan_id)
            original = load_image(directory / "original.png")
            annotated = load_image(directory / "annotated.png")
            crop = load_image(directory / "crop.png")
            processed = load_image(directory / "ocr-input.png")
        except (OSError, ValueError, KeyError) as error:
            self.problem(f"Cannot load this inspection: {error}")
            return
        self.current_id, self.source_image, self.source_name = scan_id, original, record["source"]
        self.history.clearSelection()
        for index in range(self.history.count()):
            item = self.history.item(index)
            if item.data(Qt.ItemDataRole.UserRole) == scan_id:
                self.history.setCurrentItem(item)
                break
        self.current_component_type = details.get("segmentation", {}).get("component_type", "chip")
        self.part_heading.setText("RESISTANCE" if self.current_component_type == "resistor" else "PART NUMBER")
        self.part.setReadOnly(self.current_component_type == "resistor")
        self.raw_button.setText("Source reading" if self.current_component_type == "resistor" else "Raw reading")
        self.inspection_view.set_image(annotated)
        self.original_view.set_image(original)
        self.crop_view.set_image(crop)
        self.processed_view.set_image(processed)
        self.region_button.setChecked(False)
        self.loading_record = True
        self.part.setText(record["part"])
        self.markings.setPlainText(record["text"])
        self.notes.setPlainText(record["notes"])
        self.loading_record = False
        self.dirty = False
        self.source_label.setText(f"{Path(record['source']).name}  ·  {original.shape[1]} × {original.shape[0]}")
        self.result_status.setText(f"{record['method']}\nOCR confidence {record['confidence']:.0f}% · {record['elapsed']:.1f}s")
        if self.current_component_type == "resistor":
            resistor = details["segmentation"]["resistor"]
            self.result_status.setText(f"{resistor['kind']} resistor · confirmed\n{resistor['label']}")
        candidates = details.get("candidates", [])
        self.candidates.setText(f"{len(candidates)} alternate reading(s) · confirm against the crop"
                                if candidates else "No part number found. Enter it manually.")
        if self.current_component_type == "resistor":
            self.candidates.setText(resistor["calculation"])
        self.candidates.setToolTip(", ".join(candidates))
        self.alternatives.blockSignals(True)
        self.alternatives.clear()
        self.alternatives.addItem("Choose an alternate reading…", "")
        for candidate in details.get("candidates", []):
            self.alternatives.addItem(candidate, candidate)
        self.alternatives.setVisible(self.current_component_type != "resistor")
        self.alternatives.blockSignals(False)
        self.crop_status.setText(f"{crop.shape[1]} × {crop.shape[0]} · rotated {details.get('rotation', 0)}° for OCR")
        if self.current_component_type == "resistor":
            self.crop_status.setText(f"{resistor['kind']} resistor · selected body · {crop.shape[1]} × {crop.shape[0]}")
        self.crop_tabs.setTabText(1, "Body grayscale" if self.current_component_type == "resistor" and resistor["kind"] == "THT" else "OCR input")
        self.save_state.setText("Saved locally · edits save automatically")
        self.tabs.setCurrentIndex(0)
        self.refresh_datasheet(force=True)
        self.update_actions()

    def choose_alternative(self, index):
        candidate = self.alternatives.itemData(index)
        if candidate:
            self.part.setText(candidate)

    def mark_dirty(self):
        if self.loading_record or self.current_id is None:
            return
        self.dirty = True
        self.save_state.setText("Saving changes…")
        self.autosave.start()
        self.refresh_datasheet()
        self.update_actions()

    def save_changes(self):
        if not self.dirty or self.current_id is None:
            return True
        self.autosave.stop()
        try:
            self.library.update(self.current_id, part=self.part.text().strip(), text=self.markings.toPlainText(), notes=self.notes.toPlainText())
        except Exception as error:
            LOGGER.exception("Could not save corrections")
            self.save_state.setText("Changes have not been saved")
            self.problem(f"Could not save corrections: {error}")
            return False
        self.dirty = False
        self.save_state.setText("All changes saved locally")
        self.refresh_history()
        return True

    def show_raw_reading(self):
        if self.current_id:
            details = self.library.details(self.current_id)
            if self.current_component_type == "resistor":
                resistor = details["segmentation"]["resistor"]
                source = (resistor["raw_ocr_text"] or "Manually entered SMD code.") if resistor["kind"] == "SMD" else " · ".join(resistor["bands"])
                QMessageBox.information(self, "Resistor source reading", f"{resistor['kind']} · {resistor['code']}\n\n{source}")
                return
            QMessageBox.information(self, "Original OCR reading", details.get("raw_text", "") or "No readable text detected.")

    def search_datasheet(self):
        if self.current_id is None or not self.part.text().strip() or not self.save_changes():
            return
        if self.datasheet_worker is not None and self.datasheet_worker.isRunning():
            return
        self.refresh_datasheet(force=True)
        if self.saved_pdf is not None:
            self.open_saved_pdf()
            return
        self.datasheet_worker = DatasheetWorker(self.library, self.current_id, self.part.text().strip(), self)
        self.datasheet_worker.progress.connect(self.datasheet_progress)
        self.datasheet_worker.completed.connect(self.datasheet_finished)
        self.datasheet_worker.failed.connect(self.datasheet_failed)
        self.datasheet_worker.finished.connect(self.datasheet_stopped)
        self.search_datasheet_button.setText("Finding…")
        self.datasheet_worker.start()
        self.update_actions()

    def refresh_datasheet(self, force=False):
        key = (self.current_id, self.part.text().strip().upper())
        if not force and key == self.pdf_key:
            return
        self.pdf_key = key
        self.saved_pdf = self.library.datasheet(*key) if key[0] and key[1] else None
        if self.current_component_type == "resistor":
            self.datasheet_status.setText("Resistor value decoded from the confirmed bands or printed code.")
            self.datasheet_status.setToolTip("")
        elif self.saved_pdf:
            self.datasheet_status.setText(f"PDF saved for {self.part.text().strip()}")
            self.datasheet_status.setToolTip(self.saved_pdf["url"])
        else:
            self.datasheet_status.setText("Source: AllDataSheet · review the part number first.")
            self.datasheet_status.setToolTip("")

    def datasheet_progress(self, text):
        if not self.closing:
            self.statusBar().showMessage(text)
            self.datasheet_status.setText(text)

    def datasheet_finished(self, result):
        if self.closing:
            return
        self.refresh_datasheet(force=True)
        if result.path is not None:
            self.statusBar().showMessage(f"Datasheet saved: {result.path.name} · verify the part and package")
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(result.path))):
                self.statusBar().showMessage(f"PDF saved to {result.path}; no PDF viewer could be opened")
        else:
            self.datasheet_status.setText("AllDataSheet opened · complete any browser/download check there")
            self.statusBar().showMessage(result.message)
            QDesktopServices.openUrl(QUrl(result.fallback_url))

    def datasheet_failed(self, message):
        if self.closing:
            return
        LOGGER.error("Datasheet lookup: %s", message)
        part = self.datasheet_worker.part
        self.datasheet_status.setText("PDF could not be retrieved · AllDataSheet opened")
        self.statusBar().showMessage(f"Datasheet lookup failed: {message}")
        QDesktopServices.openUrl(QUrl(search_url(part)))

    def datasheet_stopped(self):
        self.search_datasheet_button.setText("Find PDF")
        if self.datasheet_worker.was_cancelled and not self.closing:
            self.datasheet_status.setText("Datasheet lookup cancelled")
            self.statusBar().showMessage("Datasheet lookup cancelled")
        self.update_actions()

    def open_saved_pdf(self):
        self.refresh_datasheet(force=True)
        if self.saved_pdf:
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.saved_pdf["path"]))):
                self.statusBar().showMessage(f"PDF saved to {self.saved_pdf['path']}; no PDF viewer could be opened")
        self.update_actions()

    def open_alldatasheet(self):
        if self.part.text().strip() and self.save_changes():
            QDesktopServices.openUrl(QUrl(search_url(self.part.text())))

    def open_image_tools(self):
        if self.busy:
            return
        if self.tabs.currentIndex() == 2:
            self.capture_frame(run_auto=False)
        if self.source_image is None:
            return
        region = self.inspection_view.region
        if region:
            x0, y0, x1, y1 = region
            preview_image = self.source_image[y0:y1, x0:x1]
        else:
            preview_image = self.source_image
        dialog = ImageToolsDialog(preview_image, self.preferences, self, manual_region=region is not None)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            if self.save_preferences(dialog.values()):
                if dialog.analyze_now:
                    self.analyze()
                else:
                    self.statusBar().showMessage("Image/mask changes applied · press F5 when ready")

    def save_preferences(self, values):
        merged = {**self.preferences, **values}
        try:
            temporary = self.settings_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
            temporary.replace(self.settings_path)
        except OSError as error:
            self.problem(f"Could not save settings: {error}")
            return False
        self.preferences = merged
        self.update_actions()
        return True

    def export_scan(self):
        if self.current_id and self.save_changes():
            destination = QFileDialog.getExistingDirectory(self, "Export inspection to folder")
            if destination:
                try:
                    exported = self.library.export(self.current_id, Path(destination))
                    self.statusBar().showMessage(f"Exported inspection to {exported}")
                except OSError as error:
                    self.problem(f"Could not export inspection: {error}")

    def export_csv(self):
        if not self.save_changes():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export scan library", "microscope-scans.csv", "CSV (*.csv)")
        if path:
            try:
                self.library.export_csv(Path(path))
                self.statusBar().showMessage(f"Library exported to {path}")
            except OSError as error:
                self.problem(f"Could not export CSV: {error}")

    def toggle_region(self, enabled):
        if enabled:
            if self.tabs.currentIndex() == 2:
                self.capture_frame(run_auto=False)
                self.region_button.blockSignals(True)
                self.region_button.setChecked(True)
                self.region_button.blockSignals(False)
            self.tabs.setCurrentIndex(0)
            # Selection coordinates refer to the untouched source, not overlays.
            if self.source_image is not None:
                self.inspection_view.set_image(self.source_image)
        self.inspection_view.set_selection_mode(enabled)
        if enabled:
            self.statusBar().showMessage("Drag a tight box around the resistor body. The THT / SMD decoder opens when you release."
                                        if self.resistor_mode() else
                                        "Drag a box around the marking, then press F5. The selected region bypasses automatic detection.")

    def clear_region(self):
        self.inspection_view.clear_region()
        self.region_button.setChecked(False)

    def region_changed(self, region):
        self.clear_region_button.setEnabled(region is not None and not self.busy)
        if region:
            self.statusBar().showMessage(f"Selected region: {region[2] - region[0]} × {region[3] - region[1]} · F5 to read")
            if self.resistor_mode() and not self.busy and not self.resistor_dialog_pending and self.resistor_dialog is None:
                self.resistor_dialog_pending = True
                QTimer.singleShot(0, self.open_resistor_tools)
        self.update_actions()

    def open_resistor_tools(self, *, use_saved=False):
        self.resistor_dialog_pending = False
        if self.busy or self.closing or self.resistor_dialog is not None or (not self.resistor_mode() and not use_saved):
            return
        region = self.inspection_view.region
        previous = None
        if use_saved and self.current_id is not None and self.current_component_type == "resistor":
            metadata = self.library.details(self.current_id)["segmentation"]
            region, previous = metadata["roi"], metadata["resistor"]
        if self.source_image is None or region is None or not self.save_changes():
            return
        self.region_button.setChecked(False)
        dialog = ResistorToolsDialog(self.source_image, self.source_name, region, self.preferences, self, previous=previous)
        self.resistor_dialog = dialog
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result is not None:
                self.save_preferences(dialog.values())
                try:
                    record = self.library.save(dialog.result, self.preferences)
                    if previous and self.notes.toPlainText():
                        self.library.update(record["id"], part=record["part"], text=record["text"], notes=self.notes.toPlainText())
                except (OSError, ValueError, sqlite3.Error) as error:
                    self.problem(f"Could not save resistor inspection: {error}")
                    return
                self.refresh_history()
                self.show_scan(record["id"])
                self.statusBar().showMessage(f"Resistor saved · {dialog.value.label} · overlay included in export")
        finally:
            self.resistor_dialog = None
            dialog.deleteLater()

    def toggle_camera(self):
        if self.camera is not None and self.camera.isRunning():
            self.camera.requestInterruption()
            self.camera_button.setEnabled(False)
            self.camera_button.setText("Disconnecting…")
            return
        source_text = self.preferences["camera_source"].strip()
        source = int(source_text) if source_text.isdigit() else source_text
        width, height = (int(value.strip()) for value in self.preferences["resolution"].split("×"))
        self.camera = CameraWorker(source, width, height, self)
        self.camera.frame_ready.connect(self.receive_frame)
        self.camera.status.connect(self.camera_connected)
        self.camera.failed.connect(self.camera_failed)
        self.camera.finished.connect(self.camera_stopped)
        self.camera_button.setText("Connecting…")
        self.camera_button.setEnabled(False)
        self.camera.start()
        self.tabs.setCurrentIndex(2)

    def camera_connected(self, text):
        self.camera_badge.setText("CAMERA LIVE")
        self.camera_button.setText("Disconnect microscope")
        self.camera_button.setEnabled(True)
        self.camera_description.setText(f"Device {self.preferences['camera_source']} · Space captures a still frame")
        self.statusBar().showMessage(text)

    def receive_frame(self, frame):
        if self.closing:
            return
        self.latest_frame = frame
        self.live_view.set_image(frame, reset=False)
        self.camera_badge.setText(f"LIVE · {frame.shape[1]} × {frame.shape[0]}")
        self.update_actions()

    def camera_failed(self, message):
        LOGGER.error("Camera: %s", message)
        if not self.closing:
            self.problem(message)

    def camera_stopped(self):
        self.latest_frame = None
        self.camera_badge.setText("CAMERA OFF")
        self.camera_button.setText("Connect microscope")
        self.camera_button.setEnabled(True)
        self.live_view.clear_image()
        self.update_actions()

    def capture_frame(self, checked=False, *, run_auto=True):
        if self.latest_frame is None or self.busy or not self.save_changes():
            return False
        name = f"Camera {self.preferences['camera_source']} · {datetime.now().astimezone():%Y-%m-%d %H-%M-%S}"
        self.set_source(self.latest_frame.copy(), name)
        if self.resistor_mode():
            self.statusBar().showMessage("Frame captured · box the resistor body to choose THT colors or SMD code")
            return True
        if run_auto and self.preferences.get("auto_analyze_capture", False):
            self.analyze()
        elif run_auto and self.preferences.get("auto_crop", True):
            self.detect_captured_frame()
        return True

    def open_settings(self):
        if self.busy:
            self.statusBar().showMessage("Finish or cancel the current scan before changing settings.")
            return
        dialog = SettingsDialog(self.preferences, self.library.root, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.values()
            if values["model_mode"] == "Custom trained YOLO" and not Path(values["model_path"]).is_file():
                self.problem("Choose an existing segmentation model file before saving.")
                return
            if self.save_preferences(values):
                self.statusBar().showMessage("Settings saved. Reconnect the camera to apply device or resolution changes.")

    def quick_start(self):
        QMessageBox.information(self, "Your inspection workflow",
            "1. Open a photo (Ctrl+O) or connect your microscope.\n"
            "2. Focus the marking and capture a frame (Space).\n"
            "3. Analyze (F5). If needed, select a region (R) first.\n"
            "4. Review the crop, correct markings and confirm the part number.\n"
            "5. Add notes, find a datasheet PDF, or export the inspection.\n"
            "Image tools (Ctrl+I) provides histogram/mask and OCR filtering controls.\n"
            "Resistor mode: box the body, choose THT colors or SMD printed code, then confirm the value overlay.\n"
            "Capture shows the chip box first. AUTO continues OCR; MANUAL pauses until F5.\n"
            "Find chip: ON crops a chip; OFF reads the full frame or drawn region.\n"
            "Find PDF searches AllDataSheet and follows its document links.\n\n"
            "Scans and edits save locally. Select an earlier inspection in the library to return to it.\n"
            "Drop multiple images or use File → Analyze folder for a batch.\n\n"
            "Scroll to zoom; drag to pan. Escape cancels analysis.")

    def problem(self, message):
        self.statusBar().showMessage(message)
        QMessageBox.warning(self, "Microscope OCR", message)

    def dragEnterEvent(self, event):
        if not self.busy and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        self.import_images([path for path in paths if Path(path).suffix.lower() in IMAGE_EXTENSIONS])

    def closeEvent(self, event):
        if self.resistor_dialog is not None:
            self.resistor_dialog.reject()
            event.ignore()
            QTimer.singleShot(150, self.close)
            return
        if not self.save_changes():
            event.ignore()
            return
        self.closing = True
        self.batch.clear()
        self.worker.stop()
        if self.camera is not None:
            self.camera.requestInterruption()
        if self.datasheet_worker is not None:
            self.datasheet_worker.requestInterruption()
        active = (self.worker.isRunning() or (self.camera is not None and self.camera.isRunning())
                  or (self.datasheet_worker is not None and self.datasheet_worker.isRunning()))
        if active:
            self.statusBar().showMessage("Closing safely after the current processing step…")
            event.ignore()
            QTimer.singleShot(150, self.close)
            return
        self.window_settings.setValue("geometry", self.saveGeometry())
        self.window_settings.setValue("splitter", self.splitter.saveState())
        event.accept()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Microscope OCR desktop workspace")
    parser.add_argument("--data-dir", type=Path, default=default_data_directory(), help="Local library and settings directory")
    parser.add_argument("--image", type=Path, help="Open an image at startup")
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
