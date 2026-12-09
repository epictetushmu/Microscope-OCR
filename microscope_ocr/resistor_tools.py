"""Review a boxed resistor as THT color bands or an SMD printed marking."""

from time import perf_counter

from PyQt6.QtCore import QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QScrollArea, QStackedWidget, QTabWidget, QVBoxLayout, QWidget,
)

from .resistors import (COLOR_HEX, DIGITS, MULTIPLIERS, TOLERANCES, TEMP_COEFFICIENTS,
                       decode_bands, decode_smd, make_resistor_scan, read_smd_marking,
                       resistor_overlay, suggest_bands)
from .widgets import ImageView


class ResistorOCRWorker(QThread):
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, crop, settings, parent=None):
        super().__init__(parent)
        self.crop, self.settings = crop.copy(), dict(settings)

    def run(self):
        try:
            reading = read_smd_marking(self.crop, self.settings,
                cancelled=self.isInterruptionRequested, progress=self.progress.emit)
            if not self.isInterruptionRequested():
                self.completed.emit(reading)
        except InterruptedError:
            pass
        except Exception as error:
            self.failed.emit(str(error))


class ResistorToolsDialog(QDialog):
    def __init__(self, image, source, roi, settings, parent=None, *, previous=None):
        super().__init__(parent)
        self.previous = previous or {}
        if self.previous:
            settings = {**settings, "resistor_kind": self.previous["kind"],
                        "resistor_bands": len(self.previous.get("bands", [])) or settings.get("resistor_bands", 4)}
        self.image, self.source, self.roi, self.settings = image.copy(), source, tuple(roi), dict(settings)
        x0, y0, x1, y1 = map(int, roi)
        h, w = image.shape[:2]
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("Box the resistor inside the image first.")
        self.crop = image[y0:y1, x0:x1].copy()
        self.started = perf_counter()
        self.worker = None
        self.pending_close = None
        self.reading = None
        self.value = None
        self.result = None
        self.updating = True
        self.setWindowTitle("Resistor decoder · selected region")
        self.resize(1120, 780)
        self.setMinimumSize(900, 660)
        layout = QVBoxLayout(self)
        title = QLabel("Decode the selected resistor")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        subtitle = QLabel("Choose the package type, review the colors or printed code, then save the value overlay.")
        subtitle.setWordWrap(True)
        subtitle.setObjectName("muted")
        layout.addWidget(subtitle)
        body = QHBoxLayout()
        layout.addLayout(body, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(350)
        scroll.setMaximumWidth(420)
        controls = QWidget()
        controls.setObjectName("processingControls")
        control_layout = QVBoxLayout(controls)
        form = QFormLayout()
        self.kind = QComboBox()
        self.kind.addItem("THT · color bands", "THT")
        self.kind.addItem("SMD · printed code", "SMD")
        self.kind.setCurrentIndex(1 if settings.get("resistor_kind") == "SMD" else 0)
        form.addRow("Resistor type", self.kind)
        control_layout.addLayout(form)
        self.pages = QStackedWidget()
        control_layout.addWidget(self.pages)

        tht = QWidget()
        tht_layout = QVBoxLayout(tht)
        tht_layout.setContentsMargins(0, 8, 0, 0)
        tht_form = QFormLayout()
        self.band_count = QComboBox()
        for count in (3, 4, 5, 6):
            self.band_count.addItem(f"{count} bands" + (" · ±20%" if count == 3 else ""), count)
        self.band_count.setCurrentIndex(max(0, self.band_count.findData(settings.get("resistor_bands", 4))))
        tht_form.addRow("Band count", self.band_count)
        self.angle = QDoubleSpinBox()
        self.angle.setRange(-90, 90)
        self.angle.setSuffix("°")
        self.angle.setSingleStep(5)
        self.angle.setValue(self.previous.get("angle_degrees", 0))
        self.angle.setToolTip("Rotate the selected body until its long axis is horizontal. Vertical bodies rotate automatically.")
        tht_form.addRow("Straighten angle", self.angle)
        tht_layout.addLayout(tht_form)
        self.detect_button = QPushButton("Detect color bands")
        self.detect_button.clicked.connect(self.detect_colors)
        tht_layout.addWidget(self.detect_button)
        self.reverse_button = QPushButton("Reverse band order ↔")
        self.reverse_button.clicked.connect(self.reverse_colors)
        tht_layout.addWidget(self.reverse_button)
        self.band_form = QFormLayout()
        self.band_labels, self.bands = [], []
        for index in range(6):
            label, combo = QLabel(), QComboBox()
            combo.currentIndexChanged.connect(self.recalculate)
            self.band_form.addRow(label, combo)
            self.band_labels.append(label)
            self.bands.append(combo)
        tht_layout.addLayout(self.band_form)
        note = QLabel("Read along the resistor body. The tolerance band is usually at the far end. Gold/silver and brown can look alike under microscope lighting; correct any suggestion here.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        tht_layout.addWidget(note)
        tht_layout.addStretch()
        self.pages.addWidget(tht)

        smd = QWidget()
        smd_layout = QVBoxLayout(smd)
        smd_layout.setContentsMargins(0, 8, 0, 0)
        self.ocr_button = QPushButton("Read printed code · OCR")
        self.ocr_button.clicked.connect(self.start_ocr)
        smd_layout.addWidget(self.ocr_button)
        self.code = QLineEdit()
        self.code.setPlaceholderText("472, 1001, 4R7, R100, 01C…")
        self.code.setMaxLength(16)
        self.code.textChanged.connect(self.recalculate)
        smd_layout.addWidget(QLabel("Printed marking · editable"))
        smd_layout.addWidget(self.code)
        self.alternatives = QComboBox()
        self.alternatives.addItem("OCR alternatives…", "")
        self.alternatives.currentIndexChanged.connect(self.choose_alternative)
        smd_layout.addWidget(self.alternatives)
        self.scheme = QComboBox()
        for label, key in (("Automatic code format", "auto"), ("3 / 4 digit code", "digits"),
                           ("R is the decimal point", "r"), ("EIA-96 · two digits + letter", "eia96")):
            self.scheme.addItem(label, key)
        self.scheme.currentIndexChanged.connect(self.recalculate)
        smd_layout.addWidget(self.scheme)
        self.raw_ocr = QLabel("Enter the code directly, or let Tesseract suggest a reading.")
        self.raw_ocr.setWordWrap(True)
        self.raw_ocr.setObjectName("muted")
        smd_layout.addWidget(self.raw_ocr)
        note = QLabel("Examples: 472 = 47 × 100 Ω; 4R7 = 4.7 Ω; 01C = EIA-96 100 × 100 Ω.\n\nUnmarked parts cannot be decoded from an image. SMD tolerance is not inferred from the value code.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        smd_layout.addWidget(note)
        smd_layout.addStretch()
        self.pages.addWidget(smd)
        control_layout.addStretch()
        scroll.setWidget(controls)
        body.addWidget(scroll)
        right = QVBoxLayout()
        self.value_label = QLabel("Choose the bands or enter a code")
        self.value_label.setObjectName("sectionTitle")
        self.value_label.setWordWrap(True)
        right.addWidget(self.value_label)
        self.calculation = QLabel("")
        self.calculation.setWordWrap(True)
        right.addWidget(self.calculation)
        self.previews = QTabWidget()
        self.overlay = ImageView("The calculated value will appear on the image.")
        self.selected = ImageView()
        self.processed = ImageView("Read an SMD code to inspect the OCR input.")
        self.previews.addTab(self.overlay, "Value overlay")
        self.previews.addTab(self.selected, "Selected resistor / bands")
        self.previews.addTab(self.processed, "OCR input")
        self.overlay.set_image(image)
        self.selected.set_image(self.crop)
        right.addWidget(self.previews, 1)
        body.addLayout(right, 1)
        self.status = QLabel("Box only the resistor body; exclude leads and nearby components.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(self.reject)
        actions.addWidget(self.cancel)
        actions.addStretch()
        self.apply_button = QPushButton("Confirm value · overlay + save")
        self.apply_button.setProperty("primary", True)
        self.apply_button.clicked.connect(self.confirm)
        actions.addWidget(self.apply_button)
        layout.addLayout(actions)
        self.kind.currentIndexChanged.connect(self.type_changed)
        self.band_count.currentIndexChanged.connect(self.band_count_changed)
        self.angle.valueChanged.connect(self.angle_changed)
        self.updating = False
        self.rebuild_bands()
        self.pages.setCurrentIndex(self.kind.currentIndex())
        QTimer.singleShot(0, self.initial_read)

    def initial_read(self):
        if self.pending_close is None:
            if self.previous:
                if self.kind.currentData() == "SMD":
                    self.code.setText(self.previous.get("code", ""))
                    self.raw_ocr.setText("Previous OCR readings: " + (self.previous.get("raw_ocr_text") or "Manually entered code."))
                else:
                    self.set_colors(self.previous.get("bands", []))
                self.status.setText("Previous confirmed input restored. Changes save as a new inspection.")
            else:
                self.start_ocr() if self.kind.currentData() == "SMD" else self.detect_colors()

    def type_changed(self):
        self.pages.setCurrentIndex(self.kind.currentIndex())
        self.recalculate()
        if self.kind.currentData() == "SMD" and self.reading is None:
            self.start_ocr()

    def rebuild_bands(self):
        self.updating = True
        count = self.band_count.currentData()
        significant = 2 if count <= 4 else 3
        for i, combo in enumerate(self.bands):
            previous = combo.currentData()
            combo.clear()
            combo.addItem("Choose color…", None)
            if i < significant:
                role, choices = f"Band {i + 1} · digit {i + 1}", [c for c in DIGITS if i or c != "black"]
            elif i == significant:
                role, choices = f"Band {i + 1} · multiplier", MULTIPLIERS
            elif i == significant + 1:
                role, choices = f"Band {i + 1} · tolerance", TOLERANCES
            else:
                role, choices = "Band 6 · ppm/K", TEMP_COEFFICIENTS
            for color in choices:
                swatch = QPixmap(18, 18)
                swatch.fill(QColor(COLOR_HEX[color]))
                combo.addItem(QIcon(swatch), color.title(), color)
            matching = combo.findData(previous)
            combo.setCurrentIndex(max(0, matching))
            self.band_labels[i].setText(role)
            self.band_labels[i].setVisible(i < count)
            combo.setVisible(i < count)
        self.updating = False
        self.recalculate()

    def colors(self):
        return [combo.currentData() for combo in self.bands[:self.band_count.currentData()]]

    def band_count_changed(self):
        self.rebuild_bands()
        self.detect_colors()

    def set_colors(self, colors):
        self.updating = True
        for combo, color in zip(self.bands, colors):
            combo.setCurrentIndex(max(0, combo.findData(color)))
        self.updating = False
        self.recalculate()

    def detect_colors(self):
        try:
            suggestion = suggest_bands(self.crop, self.band_count.currentData(), self.angle.value())
            self.selected.set_image(suggestion.preview)
            self.status.setText(suggestion.message)
            if len(suggestion.colors) == self.band_count.currentData():
                self.set_colors(suggestion.colors)
            else:
                self.set_colors([None] * self.band_count.currentData())
        except ValueError as error:
            self.status.setText(str(error))

    def reverse_colors(self):
        self.set_colors(self.colors()[::-1])
        self.status.setText("Band order reversed. Check each color against the body.")

    def angle_changed(self):
        self.detect_colors()

    def recalculate(self):
        if self.updating:
            return
        try:
            if self.kind.currentData() == "THT":
                if any(color is None for color in self.colors()):
                    raise ValueError("Choose every band color to calculate the resistance.")
                self.value = decode_bands(self.colors())
            else:
                self.value = decode_smd(self.code.text(), self.scheme.currentData())
            self.value_label.setText(self.value.label)
            self.calculation.setText(self.value.calculation + ("\nTolerance: not encoded by this marking." if self.value.tolerance is None else ""))
            self.overlay.set_image(resistor_overlay(self.image, self.roi, self.value, self.kind.currentData()), reset=False)
        except ValueError as error:
            self.value = None
            self.value_label.setText("Value not decoded")
            self.calculation.setText(str(error))
            self.overlay.set_image(self.image, reset=False)
        self.apply_button.setEnabled(self.value is not None and not self.ocr_running())

    def ocr_running(self):
        return self.worker is not None and self.worker.isRunning()

    def start_ocr(self):
        if self.ocr_running() or self.kind.currentData() != "SMD" or self.pending_close is not None:
            return
        self.worker = ResistorOCRWorker(self.crop, self.settings, self)
        self.worker.completed.connect(self.ocr_finished)
        self.worker.failed.connect(lambda message: self.status.setText(f"OCR: {message} You can enter the code manually."))
        self.worker.progress.connect(self.status.setText)
        self.worker.finished.connect(self.ocr_stopped)
        self.kind.setEnabled(False)
        self.code.setEnabled(False)
        self.ocr_button.setEnabled(False)
        self.apply_button.setEnabled(False)
        self.worker.start()

    def ocr_finished(self, reading):
        self.reading = reading
        self.processed.set_image(reading.processed)
        self.raw_ocr.setText("OCR readings: " + (reading.text[:500] or "No readable marking."))
        self.alternatives.clear()
        self.alternatives.addItem("OCR alternatives…", "")
        for code in reading.candidates:
            self.alternatives.addItem(f"{code} → {decode_smd(code).label}", code)
        if reading.candidates:
            self.code.setText(reading.candidates[0])
            self.status.setText("OCR suggestion ready. Confirm the printed characters against the selected resistor.")
        else:
            self.status.setText("No supported SMD code found. Enter the printed marking manually.")

    def ocr_stopped(self):
        if self.pending_close is not None:
            self.done(self.pending_close)
            return
        self.kind.setEnabled(True)
        self.code.setEnabled(True)
        self.ocr_button.setEnabled(True)
        self.recalculate()

    def choose_alternative(self, index):
        code = self.alternatives.itemData(index)
        if code:
            self.code.setText(code)

    def confirm(self):
        if self.value is None or self.ocr_running():
            return
        kind = self.kind.currentData()
        self.result = make_resistor_scan(self.image, self.source, self.roi, self.value, kind,
            bands=self.colors() if kind == "THT" else [], reading=self.reading if kind == "SMD" else None,
            angle=self.angle.value() if kind == "THT" else 0, elapsed=perf_counter() - self.started)
        if kind == "SMD" and self.reading is None and self.previous.get("kind") == "SMD":
            self.result.metadata["resistor"].update(
                raw_ocr_text=self.previous.get("raw_ocr_text", ""),
                ocr_candidates=self.previous.get("ocr_candidates", []))
        self.accept()

    def values(self):
        return dict(resistor_kind=self.kind.currentData(), resistor_bands=self.band_count.currentData())

    def done(self, result):
        self.pending_close = result
        if self.ocr_running():
            self.worker.requestInterruption()
            self.status.setText("Stopping OCR after the current read…")
            self.cancel.setEnabled(False)
            return
        super().done(result)
