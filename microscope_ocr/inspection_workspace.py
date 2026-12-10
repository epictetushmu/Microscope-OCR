"""The shared canvas, component list, and selected component inspector."""

from dataclasses import replace
from time import perf_counter

import cv2
from PyQt6.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QSplitter, QStackedWidget,
    QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from .resistor_board import InspectionComponent, RotatedRegion, make_inspection_scan
from .inspection_canvas import InspectionCanvas
from .resistors import COLOR_HEX, DIGITS, MULTIPLIERS, TOLERANCES, TEMP_COEFFICIENTS
from .theme import icon
from .widgets import ImageView
from .workers import RegionRead


INSPECTION, ORIGINAL, LIVE = range(3)


def label(text="", name=None):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    if name:
        widget.setObjectName(name)
    return widget


class InspectionWorkspace(QWidget):
    changed = pyqtSignal()
    message = pyqtSignal(str)
    pdf_requested = pyqtSignal()
    site_requested = pyqtSignal()
    notes_requested = pyqtSignal()

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.image = None
        self.source = self.title = self.notes = ""
        self.entries = []
        self.active_id = None
        self.counters = {"R": 0, "U": 0}
        self.new_kind = settings.get("component_kind", "IC")
        self.dirty = False
        self.updating = False
        self.started = perf_counter()
        self.rows = {}
        self._build_canvas()
        self._build_inspector()
        self.show_selected()

    def _build_canvas(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 9, 10, 8)
        root.setSpacing(7)
        frame_row = QHBoxLayout()
        self.frame_name = label("Inspection", "sectionTitle")
        self.frame_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.frame_size = label("", "muted")
        frame_row.addWidget(self.frame_name, 1)
        frame_row.addWidget(self.frame_size)
        self.notes_button = QPushButton(icon("file-text"), "Notes")
        self.notes_button.clicked.connect(self.notes_requested.emit)
        frame_row.addWidget(self.notes_button)
        fit = QPushButton(icon("focus"), "Fit")
        fit.clicked.connect(lambda: self.active_view().fit_image())
        frame_row.addWidget(fit)
        actual = QPushButton("100%")
        actual.clicked.connect(lambda: self.active_view().actual_size())
        frame_row.addWidget(actual)
        root.addLayout(frame_row)

        self.canvas = InspectionCanvas()
        self.original_view = ImageView("Capture or open a photo to see the original.")
        self.live_view = ImageView("Connect a microscope camera to see the live image.")
        self.tabs = QTabWidget()
        self.tabs.addTab(self.canvas, "Inspection")
        self.tabs.addTab(self.original_view, "Original")
        self.tabs.addTab(self.live_view, "Live")

        self.table = QTreeWidget()
        self.table.setHeaderLabels(("Ref", "Type", "Part or resistance", "Status"))
        self.table.setRootIsDecorated(False)
        self.table.setUniformRowHeights(True)
        self.table.setAlternatingRowColors(True)
        self.table.header().setStretchLastSection(False)
        self.table.header().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 58)
        self.table.setColumnWidth(1, 62)
        self.table.setColumnWidth(3, 104)
        self.table.setMinimumHeight(78)
        table_panel = QWidget()
        table_layout = QVBoxLayout(table_panel)
        table_layout.setContentsMargins(0, 3, 0, 0)
        table_layout.setSpacing(4)
        table_row = QHBoxLayout()
        self.summary = label("Components", "muted")
        table_row.addWidget(self.summary)
        table_row.addStretch()
        self.toggle_table = QPushButton("Hide list")
        self.toggle_table.setCheckable(True)
        self.toggle_table.toggled.connect(self.toggle_component_list)
        table_row.addWidget(self.toggle_table)
        table_layout.addLayout(table_row)
        table_layout.addWidget(self.table, 1)
        self.image_splitter = QSplitter(Qt.Orientation.Vertical)
        self.image_splitter.addWidget(self.tabs)
        self.image_splitter.addWidget(table_panel)
        self.image_splitter.setChildrenCollapsible(False)
        self.image_splitter.setStretchFactor(0, 1)
        self.image_splitter.setSizes([500, 155])
        root.addWidget(self.image_splitter, 1)
        self.canvas.region_created.connect(self.add_region)
        self.canvas.selected_changed.connect(self.select)
        self.canvas.geometry_changed.connect(self.geometry_changed)
        self.canvas.remove_requested.connect(self.remove_selected)
        self.canvas.message.connect(self.message.emit)
        self.table.currentItemChanged.connect(self.row_selected)

    def _build_inspector(self):
        self.inspector = QWidget()
        self.inspector.setObjectName("inspectorPanel")
        self.inspector.setMinimumWidth(296)
        layout = QVBoxLayout(self.inspector)
        layout.setContentsMargins(11, 10, 11, 8)
        layout.setSpacing(8)
        selection = QHBoxLayout()
        self.selection_title = label("No box selected", "sectionTitle")
        self.status = label("", "reviewBadge")
        selection.addWidget(self.selection_title, 1)
        selection.addWidget(self.status)
        layout.addLayout(selection)

        fields = QHBoxLayout()
        self.kind = QComboBox()
        self.kind.addItem("IC · marking", "IC")
        self.kind.addItem("THT · color bands", "THT")
        self.kind.addItem("SMD · printed code", "SMD")
        self.kind.setAccessibleName("Selected component type")
        self.kind.currentIndexChanged.connect(self.type_changed)
        fields.addWidget(self.kind, 1)
        self.angle = QDoubleSpinBox()
        self.angle.setRange(-180, 180)
        self.angle.setDecimals(1)
        self.angle.setSuffix("°")
        self.angle.setKeyboardTracking(False)
        self.angle.setAccessibleName("Box rotation")
        self.angle.setToolTip("Box rotation. You can also drag the round handle on the image.")
        self.angle.valueChanged.connect(self.angle_changed)
        fields.addWidget(self.angle)
        layout.addLayout(fields)

        self.previews = QTabWidget()
        self.crop_view = ImageView("Draw or select a box to see its crop.")
        self.ocr_view = ImageView("The image used to read the marking.")
        self.mask_view = ImageView()
        self.previews.addTab(self.crop_view, "Crop")
        self.previews.addTab(self.ocr_view, "OCR input")
        self.previews.addTab(self.mask_view, "Mask")
        self.previews.setTabVisible(2, False)
        self.previews.setFixedHeight(154)
        layout.addWidget(self.previews)

        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_ic())
        self.pages.addWidget(self._build_tht())
        self.pages.addWidget(self._build_smd())
        scroll = QScrollArea()
        scroll.setObjectName("componentFields")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.pages)
        layout.addWidget(scroll, 1)

        footer = QFrame()
        footer.setObjectName("reviewFooter")
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(0, 8, 0, 0)
        footer_layout.setSpacing(5)
        self.value_label = label("", "selectionValue")
        self.value_label.setWordWrap(True)
        footer_layout.addWidget(self.value_label)
        self.calculation = label("", "muted")
        self.calculation.setWordWrap(True)
        footer_layout.addWidget(self.calculation)
        actions = QHBoxLayout()
        self.confirm_button = QPushButton(icon("check", "#122c25"), "Confirm")
        self.confirm_button.setProperty("primary", True)
        self.confirm_button.clicked.connect(self.confirm_selected)
        self.unread_button = QPushButton("Mark unread")
        self.unread_button.clicked.connect(self.mark_unread)
        actions.addWidget(self.confirm_button, 1)
        actions.addWidget(self.unread_button)
        footer_layout.addLayout(actions)
        self.pdf_row = QWidget()
        pdf_layout = QHBoxLayout(self.pdf_row)
        pdf_layout.setContentsMargins(0, 0, 0, 0)
        self.pdf_button = QPushButton(icon("file-text"), "Find PDF")
        self.pdf_button.clicked.connect(self.pdf_requested.emit)
        self.site_button = QPushButton("AllDataSheet ↗")
        self.site_button.clicked.connect(self.site_requested.emit)
        pdf_layout.addWidget(self.pdf_button, 1)
        pdf_layout.addWidget(self.site_button)
        footer_layout.addWidget(self.pdf_row)
        layout.addWidget(footer)

    def _control_page(self):
        page = QWidget()
        page.setObjectName("processingControls")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(3, 5, 3, 4)
        layout.setSpacing(5)
        return page, layout

    def _build_ic(self):
        page, layout = self._control_page()
        layout.addWidget(label("Part number"))
        self.part = QLineEdit()
        self.part.setMaxLength(100)
        self.part.setObjectName("monospace")
        self.part.setPlaceholderText("Read or enter the part number")
        self.part.textChanged.connect(self.input_changed)
        layout.addWidget(self.part)
        self.ic_alternatives = QComboBox()
        self.ic_alternatives.currentIndexChanged.connect(lambda: self.choose_alternative(self.ic_alternatives, self.part))
        layout.addWidget(self.ic_alternatives)
        layout.addWidget(label("Marking"))
        self.marking = QPlainTextEdit()
        self.marking.setObjectName("monospace")
        self.marking.setPlaceholderText("Correct the OCR text here")
        self.marking.setMinimumHeight(56)
        self.marking.setMaximumHeight(80)
        self.marking.textChanged.connect(self.input_changed)
        layout.addWidget(self.marking)
        layout.addStretch()
        return page

    def _build_tht(self):
        page, layout = self._control_page()
        row = QHBoxLayout()
        self.band_count = QComboBox()
        for count in (3, 4, 5, 6):
            self.band_count.addItem(f"{count} bands", count)
        self.band_count.currentIndexChanged.connect(self.count_changed)
        row.addWidget(self.band_count, 1)
        reverse = QPushButton(icon("rotate-ccw"), "Reverse")
        reverse.setToolTip("Reverse the reading order of the bands")
        reverse.clicked.connect(self.reverse_colors)
        row.addWidget(reverse)
        layout.addLayout(row)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(3)
        self.bands, self.band_labels = [], []
        for index in range(6):
            title = label()
            combo = QComboBox()
            combo.currentIndexChanged.connect(self.input_changed)
            row, col = divmod(index, 2)
            grid.addWidget(title, row * 2, col)
            grid.addWidget(combo, row * 2 + 1, col)
            self.bands.append(combo)
            self.band_labels.append(title)
        layout.addLayout(grid)
        layout.addStretch()
        return page

    def _build_smd(self):
        page, layout = self._control_page()
        layout.addWidget(label("Printed code"))
        self.code = QLineEdit()
        self.code.setObjectName("monospace")
        self.code.setMaxLength(16)
        self.code.setPlaceholderText("472, 4R7, 01C…")
        self.code.textChanged.connect(self.input_changed)
        layout.addWidget(self.code)
        self.smd_alternatives = QComboBox()
        self.smd_alternatives.currentIndexChanged.connect(lambda: self.choose_alternative(self.smd_alternatives, self.code))
        layout.addWidget(self.smd_alternatives)
        self.scheme = QComboBox()
        for title, key in (("Automatic code format", "auto"), ("3 / 4 digits", "digits"),
                           ("R decimal notation", "r"), ("EIA-96", "eia96")):
            self.scheme.addItem(title, key)
        self.scheme.currentIndexChanged.connect(self.input_changed)
        layout.addWidget(self.scheme)
        layout.addStretch()
        return page

    def toggle_component_list(self, hidden):
        self.table.setVisible(not hidden)
        self.toggle_table.setText("Show list" if hidden else "Hide list")
        self.image_splitter.setSizes([520, 33 if hidden else 134])

    def active_view(self):
        return (self.canvas, self.original_view, self.live_view)[self.tabs.currentIndex()]

    def current(self):
        return next((entry for entry in self.entries if entry.ref == self.active_id), None)

    def load_image(self, image, source, records=None, *, title="", notes="", directory=None):
        entries = [InspectionComponent.restore(image, data, directory) for data in records or []]
        self.image, self.source, self.title, self.notes = image, source, title, notes
        self.entries = entries
        for prefix in ("R", "U"):
            self.counters[prefix] = max((int(item.ref[1:]) for item in entries if item.ref.startswith(prefix)), default=0)
        self.active_id = entries[0].ref if entries else None
        self.canvas.load_image(image)
        self.original_view.set_image(image)
        self.tabs.setCurrentIndex(INSPECTION)
        self.frame_name.setText(title or source)
        self.frame_name.setToolTip(source)
        self.frame_size.setText(f"{image.shape[1]} × {image.shape[0]}")
        self.dirty = False
        self.started = perf_counter()
        self.rebuild_rows()
        self.show_selected()

    def mark_dirty(self):
        self.dirty = True
        self.refresh()

    def begin_add(self):
        self.tabs.setCurrentIndex(INSPECTION)
        self.canvas.set_adding(True)
        self.message.emit(f"Drag a box around the {self.new_kind} body. Select it to move, resize, or rotate.")

    def add_region(self, region, kind=None):
        if self.image is None or not region.inside(self.image):
            return None
        kind = kind or self.new_kind
        prefix = "U" if kind == "IC" else "R"
        self.counters[prefix] += 1
        count = self.settings.get("resistor_bands", 4)
        if count not in (3, 4, 5, 6):
            count = 4
        entry = InspectionComponent(f"{prefix}{self.counters[prefix]}", kind, region, count, [None] * count)
        self.entries.append(entry)
        self.active_id = entry.ref
        self.dirty = True
        self.rebuild_rows()
        self.show_selected()
        return entry

    def add_detected(self, preview):
        quad = preview.metadata.get("body_quad")
        if quad is None:
            x, y, w, h = cv2.boundingRect(preview.mask)
            quad = ((x, y), (x + w - 1, y), (x + w - 1, y + h - 1), (x, y + h - 1))
        region = RotatedRegion.from_quad(quad, self.image)
        existing = self.current()
        if existing and existing.kind == "IC" and existing.detected_crop is not None:
            entry = existing
            entry.invalidate_geometry(region)
        else:
            entry = self.add_region(region, "IC")
        if entry:
            entry.detected_crop = preview.crop
            entry.detection_mask = preview.mask
            entry.detection = dict(preview.metadata)
            self.dirty = True
            self.show_selected()
        return entry

    def row_selected(self, row, previous):
        if not self.updating and row is not None:
            self.select(row.data(0, Qt.ItemDataRole.UserRole))

    def select(self, ref):
        if ref not in self.rows:
            return
        self.active_id = ref
        self.show_selected()

    def rebuild_rows(self):
        with QSignalBlocker(self.table):
            self.table.clear()
            self.rows = {}
            for entry in self.entries:
                row = QTreeWidgetItem()
                row.setData(0, Qt.ItemDataRole.UserRole, entry.ref)
                self.table.addTopLevelItem(row)
                self.rows[entry.ref] = row
            if self.active_id in self.rows:
                self.table.setCurrentItem(self.rows[self.active_id])

    def show_selected(self):
        entry = self.current()
        self.updating = True
        if entry:
            with QSignalBlocker(self.table):
                self.table.setCurrentItem(self.rows[entry.ref])
            self.kind.setCurrentIndex(self.kind.findData(entry.kind))
            self.angle.setValue(entry.region.angle)
            self.pages.setCurrentIndex(("IC", "THT", "SMD").index(entry.kind))
            self.part.setText(entry.part)
            self.marking.setPlainText(entry.marking)
            self.code.setText(entry.code)
            self.scheme.setCurrentIndex(max(0, self.scheme.findData(entry.scheme)))
            self.band_count.setCurrentIndex(self.band_count.findData(entry.band_count))
            if entry.kind == "THT":
                self.fill_bands(entry)
            for combo in (self.ic_alternatives, self.smd_alternatives):
                combo.clear()
                combo.addItem("OCR alternatives…", "")
                for candidate in entry.reading.candidates if entry.reading else ():
                    combo.addItem(candidate, candidate)
                combo.setVisible(combo.count() > 1)
            crop = entry.band_preview if entry.band_preview is not None else entry.crop(self.image)
            self.crop_view.set_image(crop)
            if entry.reading is not None:
                self.ocr_view.set_image(entry.reading.processed)
            else:
                self.ocr_view.clear_image()
            self.previews.setTabVisible(2, entry.detection_mask is not None)
            if entry.detection_mask is not None:
                self.mask_view.set_image(entry.detection_mask)
            else:
                self.mask_view.clear_image()
            self.previews.setCurrentIndex(0)
        else:
            self.crop_view.clear_image()
            self.ocr_view.clear_image()
            self.mask_view.clear_image()
            self.previews.setTabVisible(2, False)
        self.updating = False
        self.refresh()

    def fill_bands(self, entry):
        digits = 2 if entry.band_count <= 4 else 3
        for index, combo in enumerate(self.bands):
            if index < digits:
                title, choices = f"Digit {index + 1}", [color for color in DIGITS if index or color != "black"]
            elif index == digits:
                title, choices = "Multiplier", MULTIPLIERS
            elif index == digits + 1:
                title, choices = "Tolerance", TOLERANCES
            else:
                title, choices = "Temp. coeff.", TEMP_COEFFICIENTS
            combo.clear()
            combo.addItem("Choose…", None)
            for color in choices:
                swatch = QPixmap(13, 13)
                swatch.fill(QColor(COLOR_HEX[color]))
                combo.addItem(QIcon(swatch), color.title(), color)
            color = entry.bands[index] if index < len(entry.bands) else None
            combo.setCurrentIndex(max(0, combo.findData(color)))
            self.band_labels[index].setText(title)
            combo.setAccessibleName(title)
            self.band_labels[index].setVisible(index < entry.band_count)
            combo.setVisible(index < entry.band_count)

    def refresh(self):
        entry = self.current()
        self.canvas.set_entries(self.entries, self.active_id)
        confirmed = sum(item.confirmed for item in self.entries)
        self.summary.setText(f"Components  ·  {confirmed}/{len(self.entries)} confirmed")
        for item in self.entries:
            row = self.rows[item.ref]
            row.setText(0, item.ref)
            row.setText(1, item.kind)
            row.setText(2, item.display_value or "—")
            row.setText(3, item.status)
            row.setForeground(3, QBrush(QColor("#9debd3" if item.confirmed else "#f5ca91")))
        self.notes_button.setEnabled(self.image is not None)
        self.kind.setEnabled(entry is not None)
        self.angle.setEnabled(entry is not None)
        self.pages.setVisible(entry is not None)
        self.selection_title.setText(f"{entry.ref} · {entry.kind}" if entry else "No box selected")
        self.status.setVisible(entry is not None)
        if entry:
            self.status.setText(entry.status)
            self.status.setProperty("tone", "confirmed" if entry.confirmed else "review")
            self.status.style().unpolish(self.status)
            self.status.style().polish(self.status)
        self.value_label.setText(entry.display_value if entry else "")
        self.value_label.setVisible(bool(self.value_label.text()))
        calculation = entry.value.calculation if entry and entry.value and not entry.unread else ""
        if entry and not entry.unread and entry.value is None:
            if entry.kind == "SMD" and entry.code.strip():
                calculation = "Check the printed code or choose its format."
            elif entry.kind == "THT" and all(entry.bands):
                calculation = "Check the band colors and reading direction."
        self.calculation.setText(calculation)
        self.calculation.setVisible(bool(calculation))
        self.confirm_button.setEnabled(bool(entry and entry.ready_to_confirm and not entry.confirmed))
        self.unread_button.setEnabled(bool(entry and not entry.unread))
        self.pdf_row.setVisible(bool(entry and entry.kind == "IC"))
        self.changed.emit()

    def recalculate(self, entry):
        try:
            entry.calculate()
        except ValueError:
            pass

    def input_changed(self):
        entry = self.current()
        if self.updating or entry is None:
            return
        entry.revision += 1
        entry.confirmed = entry.unread = False
        if entry.kind == "IC":
            entry.part, entry.marking = self.part.text(), self.marking.toPlainText()
        elif entry.kind == "SMD":
            entry.code, entry.scheme = self.code.text(), self.scheme.currentData()
        else:
            entry.bands = [combo.currentData() for combo in self.bands[:entry.band_count]]
        self.recalculate(entry)
        self.mark_dirty()

    def choose_alternative(self, combo, field):
        if not self.updating and combo.currentData():
            field.setText(combo.currentData())

    def type_changed(self):
        entry = self.current()
        if self.updating or entry is None:
            return
        entry.kind = self.kind.currentData()
        entry.clear_reading()
        self.dirty = True
        self.show_selected()

    def count_changed(self):
        entry = self.current()
        if self.updating or entry is None:
            return
        entry.band_count = self.band_count.currentData()
        entry.clear_reading()
        self.dirty = True
        self.show_selected()

    def reverse_colors(self):
        entry = self.current()
        if entry and entry.kind == "THT":
            entry.bands.reverse()
            entry.revision += 1
            entry.confirmed = entry.unread = False
            entry.band_preview = None
            self.recalculate(entry)
            self.dirty = True
            self.show_selected()

    def angle_changed(self, angle):
        entry = self.current()
        if self.updating or entry is None:
            return
        region = replace(entry.region, angle=angle)
        if region != entry.region and not self.canvas.change_region(entry.ref, region):
            self.show_selected()

    def geometry_changed(self, ref, region):
        entry = next((item for item in self.entries if item.ref == ref), None)
        if entry:
            entry.invalidate_geometry(region)
            self.dirty = True
            self.show_selected()
            self.message.emit(f"{ref} box moved. Read the updated crop.")

    def remove_selected(self):
        if self.current() is None:
            return
        self.entries = [item for item in self.entries if item.ref != self.active_id]
        self.active_id = self.entries[-1].ref if self.entries else None
        self.dirty = True
        self.rebuild_rows()
        self.show_selected()

    def confirm_selected(self):
        entry = self.current()
        if entry and entry.ready_to_confirm:
            entry.confirmed = True
            entry.unread = False
            entry.revision += 1
            self.mark_dirty()
            self.message.emit(f"{entry.ref} confirmed · {entry.display_value}")

    def mark_unread(self):
        entry = self.current()
        if entry:
            entry.unread, entry.confirmed = True, False
            entry.revision += 1
            self.mark_dirty()
            self.message.emit(f"{entry.ref} marked unread. You can save the inspection and return to it later.")

    def requests(self, entries):
        return [RegionRead(item.ref, item.revision, item.kind, item.region, item.band_count, item.detected_crop)
                for item in entries]

    def apply_reading(self, request, result):
        entry = next((item for item in self.entries if item.ref == request.ref), None)
        if entry is None or entry.revision != request.revision:
            return
        entry.confirmed = False
        if request.kind == "THT":
            entry.band_preview = result.preview
            entry.bands = result.colors if len(result.colors) == entry.band_count else [None] * entry.band_count
            message = result.message
        else:
            entry.reading = result
            suggestion = result.candidates[0] if result.candidates else ""
            if request.kind == "IC":
                entry.part, entry.marking = suggestion, result.text
            else:
                entry.code = suggestion
            message = "Check the suggested reading." if suggestion else "Enter the marking manually or mark this box unread."
        self.recalculate(entry)
        entry.unread = not entry.ready_to_confirm
        self.dirty = True
        if entry.ref == self.active_id:
            self.show_selected()
        else:
            self.refresh()
        self.message.emit(f"{entry.ref} · {message}")

    def snapshot(self):
        return make_inspection_scan(self.image, self.source, self.entries, self.title, self.notes,
                                    perf_counter() - self.started)
