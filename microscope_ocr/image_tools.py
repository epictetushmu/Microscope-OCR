"""Clear mask and text-image controls with immediate, labeled previews."""

import cv2
import numpy as np
from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QSpinBox, QSplitter, QTabWidget, QVBoxLayout,
    QWidget, QScrollArea,
)

from .processing import PROCESSING_DEFAULTS, image_statistics, prepare_gray, settings_mask
from .widgets import ImageView


class HistogramView(QWidget):
    def __init__(self, histogram, parent=None):
        super().__init__(parent)
        self.histogram = histogram
        self.darkness, self.ceiling = 80, 170
        self.setMinimumHeight(115)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101822"))
        plot = QRectF(12, 12, self.width() - 24, self.height() - 36)
        values = np.log1p(self.histogram)
        peak = max(1, values.max())
        painter.setPen(QPen(QColor("#8596ad"), max(1, plot.width() / 256)))
        for index, value in enumerate(values):
            x = plot.left() + index / 255 * plot.width()
            painter.drawLine(int(x), int(plot.bottom()), int(x), int(plot.bottom() - value / peak * plot.height()))
        for threshold, color in ((self.darkness, "#71e6bf"), (self.ceiling, "#e5b775")):
            painter.setPen(QPen(QColor(color), 2))
            x = plot.left() + threshold / 255 * plot.width()
            painter.drawLine(int(x), int(plot.top()), int(x), int(plot.bottom()))
        painter.setPen(QColor("#a3b2c7"))
        painter.drawText(12, self.height() - 6, "Black  0           Image brightness           255  White")


class ImageToolsDialog(QDialog):
    def __init__(self, image, settings, parent=None, *, manual_region=False):
        super().__init__(parent)
        self.setWindowTitle("Adjust image and mask")
        self.resize(1120, 690)
        self.settings = {**PROCESSING_DEFAULTS, **settings}
        self.manual_region = manual_region
        self.analyze_now = False
        self.sliders = {}
        scale = min(1.0, 900 / max(image.shape[:2]))
        self.image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
        layout = QVBoxLayout(self)
        title = QLabel("Adjust the mask or improve the text image")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        scope = QLabel("Editing your selected region. Detection is bypassed for this scan." if manual_region else
                       "Mask = where to look for the chip. Text image = how the marking is read. Your original stays unchanged.")
        scope.setWordWrap(True)
        scope.setObjectName("muted")
        layout.addWidget(scope)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, 1)
        self.control_tabs = QTabWidget()
        self.mask_scroll, mask_panel = self.control_page("1 · Chip mask")
        form = QFormLayout()
        form.setSpacing(10)
        mask_panel.addLayout(form)
        self.auto_crop = QCheckBox("Find and crop a chip before reading")
        self.auto_crop.setChecked(self.settings.get("auto_crop", True))
        self.auto_crop.setEnabled(not manual_region)
        form.addRow("Detection", self.auto_crop)
        self.strategy = QComboBox()
        for label, value in (("AI + adjustable mask bars", "hybrid"),
                             ("AI only · these bars are not used", "segmentation"),
                             ("Use only these mask bars", "classical")):
            self.strategy.addItem(label, value)
        self.strategy.setCurrentIndex(max(0, self.strategy.findData(self.settings["crop_strategy"])))
        form.addRow("How to find it", self.strategy)
        self.mask_mode = QComboBox()
        for label, value in (("Black and gray areas", "both"), ("Black areas only", "black"), ("Gray areas only", "gray")):
            self.mask_mode.addItem(label, value)
        self.mask_mode.setCurrentIndex(max(0, self.mask_mode.findData(self.settings["mask_mode"])))
        form.addRow("Include", self.mask_mode)
        self.mask_help = self.help_label("")
        mask_panel.addWidget(self.mask_help)
        self.darkness = self.slider_row(mask_panel, "Black threshold", self.settings["darkness"],
            "Only very dark pixels", "Include lighter pixels",
            "Raise this to classify lighter pixels as black. Green shows the selected pixels.")
        self.similarity = self.slider_row(mask_panel, "Allow color in gray areas", self.settings["gray_similarity"],
            "Neutral gray only", "Allow more color",
            "Lower this to reject the colored circuit board. Raise it if the package has a color tint.")
        self.ceiling = self.slider_row(mask_panel, "Maximum gray brightness", self.settings["gray_ceiling"],
            "Dark gray only", "Include light gray",
            "Lower this to exclude bright pins and white backgrounds. Raise it to include lighter package areas.")
        self.histogram = HistogramView(image_statistics(self.image)["histogram"])
        mask_panel.addWidget(self.histogram)
        self.stats = self.help_label("")
        mask_panel.addWidget(self.stats)
        mask_panel.addStretch()

        self.text_scroll, text_panel = self.control_page("2 · Text image")
        text_panel.addWidget(self.help_label("These adjustments change the image sent to OCR. They do not change which pixels the chip mask selects."))
        self.brightness = self.slider_row(text_panel, "Brightness", self.settings["brightness"],
            "Darker", "Lighter", "Move right to brighten a dark marking; move left to reduce glare.", -100, 100)
        self.contrast = self.slider_row(text_panel, "Contrast (%)", self.settings["contrast"],
            "Softer contrast", "Stronger contrast", "Increase the separation between the marking and its background.", 50, 200)
        ocr_form = QFormLayout()
        ocr_form.setSpacing(12)
        text_panel.addLayout(ocr_form)
        self.filter = QComboBox()
        for label, value in (("Off · keep fine detail", "none"), ("Median · remove dots", "median"),
                             ("Mean · soften noise", "mean"), ("Bilateral · preserve edges", "bilateral")):
            self.filter.addItem(label, value)
        self.filter.setCurrentIndex(max(0, self.filter.findData(self.settings["ocr_filter"])))
        ocr_form.addRow("Noise removal", self.filter)
        self.kernel = QComboBox()
        self.kernel.addItems(["3", "5", "7"])
        self.kernel.setCurrentText(str(self.settings["filter_kernel"]))
        ocr_form.addRow("Smoothing size", self.kernel)
        text_panel.addWidget(self.help_label("3 = gentle smoothing; 7 = stronger smoothing. Strong smoothing can erase tiny letters."))
        self.polarity = QComboBox()
        for label, value in (("Choose automatically", "auto"), ("Light letters on dark · invert", "light"),
                             ("Dark letters on light", "dark")):
            self.polarity.addItem(label, value)
        self.polarity.setCurrentIndex(max(0, self.polarity.findData(self.settings["ocr_polarity"])))
        ocr_form.addRow("Text/background", self.polarity)
        self.adaptive = QCheckBox("Try local black/white contrast for uneven lighting")
        self.adaptive.setChecked(self.settings["adaptive_threshold"])
        text_panel.addWidget(self.adaptive)
        self.uppercase = QCheckBox("Read uppercase letters and digits only")
        self.uppercase.setChecked(self.settings["uppercase_only"])
        text_panel.addWidget(self.uppercase)
        self.rotate = QCheckBox("Try all four text directions automatically")
        self.rotate.setChecked(self.settings["auto_rotate"])
        text_panel.addWidget(self.rotate)
        text_panel.addStretch()
        self.control_tabs.setMinimumWidth(460)
        splitter.addWidget(self.control_tabs)

        preview_panel = QWidget()
        preview_layout = QVBoxLayout(preview_panel)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        self.preview_hint = self.help_label("")
        preview_layout.addWidget(self.preview_hint)
        self.previews = QTabWidget()
        self.original = ImageView()
        self.mask = ImageView()
        self.binary = ImageView()
        self.processed = ImageView()
        for viewer, label in ((self.original, "Original"), (self.mask, "Selected pixels"),
                              (self.binary, "Black/white mask"), (self.processed, "Text image")):
            self.previews.addTab(viewer, label)
        self.original.set_image(self.image)
        preview_layout.addWidget(self.previews, 1)
        splitter.addWidget(preview_panel)
        splitter.setSizes([470, 700])
        self.controls_scroll = self.mask_scroll
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(100)
        self.preview_timer.timeout.connect(self.refresh_preview)
        for combo in (self.strategy, self.mask_mode, self.filter, self.kernel, self.polarity):
            combo.currentIndexChanged.connect(self.schedule_preview)
        for spin in (self.darkness, self.similarity, self.ceiling, self.brightness, self.contrast):
            spin.valueChanged.connect(self.schedule_preview)
        for check in (self.auto_crop, self.adaptive, self.uppercase, self.rotate):
            check.toggled.connect(self.schedule_preview)
        self.control_tabs.currentChanged.connect(self.control_tab_changed)
        self.previews.currentChanged.connect(self.preview_tab_changed)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Reset)
        buttons.button(QDialogButtonBox.StandardButton.Apply).setText("Apply changes")
        buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(self.accept)
        buttons.button(QDialogButtonBox.StandardButton.Reset).setText("Reset adjustments")
        buttons.button(QDialogButtonBox.StandardButton.Reset).clicked.connect(self.reset_adjustments)
        buttons.rejected.connect(self.reject)
        self.apply_analyze_button = QPushButton("Apply + analyze now")
        self.apply_analyze_button.setProperty("primary", True)
        self.apply_analyze_button.clicked.connect(self.apply_and_analyze)
        buttons.addButton(self.apply_analyze_button, QDialogButtonBox.ButtonRole.ActionRole)
        layout.addWidget(buttons)
        self.control_tabs.setCurrentIndex(1 if manual_region else 0)
        self.control_tab_changed(self.control_tabs.currentIndex())
        self.refresh_preview()

    @staticmethod
    def help_label(text):
        label = QLabel(text)
        label.setWordWrap(True)
        label.setObjectName("muted")
        return label

    def control_page(self, label):
        widget = QWidget()
        widget.setObjectName("processingControls")
        widget.setMinimumWidth(425)
        panel = QVBoxLayout(widget)
        panel.setSpacing(13)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(widget)
        self.control_tabs.addTab(scroll, label)
        return scroll, panel

    def slider_row(self, panel, title, value, low, high, explanation, minimum=0, maximum=255):
        widget = QWidget()
        column = QVBoxLayout(widget)
        column.setContentsMargins(0, 2, 0, 2)
        column.setSpacing(5)
        heading = QLabel(title)
        heading.setStyleSheet("font-weight: 600; font-size: 13px;")
        column.addWidget(heading)
        row = QHBoxLayout()
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setMinimumWidth(75)
        spin.setValue(int(value))
        slider.setValue(int(value))
        slider.valueChanged.connect(spin.setValue)
        spin.valueChanged.connect(slider.setValue)
        slider.setToolTip(explanation)
        spin.setToolTip(explanation)
        row.addWidget(slider, 1)
        row.addWidget(spin)
        column.addLayout(row)
        ends = QHBoxLayout()
        ends.addWidget(self.help_label(low))
        ends.addStretch()
        ends.addWidget(self.help_label(high))
        column.addLayout(ends)
        column.addWidget(self.help_label(explanation))
        panel.addWidget(widget)
        self.sliders[spin] = slider
        return spin

    def control_tab_changed(self, index):
        self.controls_scroll = self.mask_scroll if index == 0 else self.text_scroll
        self.previews.setCurrentWidget(self.mask if index == 0 else self.processed)
        self.refresh_preview()

    def preview_tab_changed(self, *_):
        viewer = self.previews.currentWidget()
        if viewer is not self.original:
            index = 1 if viewer is self.processed else 0
            self.control_tabs.blockSignals(True)
            self.control_tabs.setCurrentIndex(index)
            self.control_tabs.blockSignals(False)
            self.controls_scroll = self.text_scroll if index else self.mask_scroll
        self.update_preview_hint()

    def schedule_preview(self, *_):
        text_mode = self.control_tabs.currentIndex() == 1
        if text_mode:
            self.previews.setCurrentWidget(self.processed)
        elif self.previews.currentWidget() not in (self.mask, self.binary):
            self.previews.setCurrentWidget(self.mask)
        self.preview_timer.start()

    def values(self):
        return dict(auto_crop=self.auto_crop.isChecked(), crop_strategy=self.strategy.currentData(),
                    mask_mode=self.mask_mode.currentData(), darkness=self.darkness.value(),
                    gray_similarity=self.similarity.value(), gray_ceiling=self.ceiling.value(),
                    brightness=self.brightness.value(), contrast=self.contrast.value(),
                    ocr_filter=self.filter.currentData(), filter_kernel=int(self.kernel.currentText()),
                    ocr_polarity=self.polarity.currentData(), adaptive_threshold=self.adaptive.isChecked(),
                    uppercase_only=self.uppercase.isChecked(), auto_rotate=self.rotate.isChecked())

    def update_preview_hint(self):
        viewer = self.previews.currentWidget()
        if viewer is self.original:
            text = "Original image · unchanged. Choose Selected pixels or Text image to see your adjustments."
        elif viewer is self.processed:
            text = "Text image · brightness, contrast, noise removal and text/background controls change this preview."
        elif viewer is self.binary:
            text = "Black/white mask · white pixels are included; black pixels are ignored."
        else:
            text = "Mask preview · GREEN pixels are selected. The chip mask bars change the green area immediately."
        self.preview_hint.setText(text)

    def refresh_preview(self):
        settings = self.values()
        uses_bars = settings["auto_crop"] and settings["crop_strategy"] != "segmentation" and not self.manual_region
        self.strategy.setEnabled(settings["auto_crop"] and not self.manual_region)
        self.mask_mode.setEnabled(uses_bars)
        for spin in (self.darkness, self.similarity, self.ceiling):
            spin.parentWidget().setEnabled(uses_bars)
        self.kernel.setEnabled(settings["ocr_filter"] != "none")
        if self.manual_region:
            help_text = "A region is selected: detection and mask bars are bypassed. Use Text image, or clear the region in the main window."
        elif not settings["auto_crop"]:
            help_text = "Chip detection is OFF. No mask is applied; OCR reads the full image. Enable Detection to use the mask."
        elif not uses_bars:
            help_text = "AI-only mode: these bars are not used. Choose AI + adjustable mask bars, or Use only these mask bars, to adjust selection."
        else:
            help_text = "Move a bar and watch the GREEN area change. AI + mask mode also limits this selection to the detected chip."
        self.mask_help.setText(help_text)
        mask = settings_mask(self.image, settings) if uses_bars else np.zeros(self.image.shape[:2], np.uint8)
        overlay = self.image.copy()
        selected = mask > 0
        overlay[selected] = (overlay[selected] * 0.55 + np.array([80, 225, 125]) * 0.45).astype(np.uint8)
        self.mask.set_image(overlay, reset=self.mask.item is None)
        self.binary.set_image(mask, reset=self.binary.item is None)
        gray = prepare_gray(self.image, settings)
        if settings["adaptive_threshold"]:
            gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 9)
        self.processed.set_image(gray, reset=self.processed.item is None)
        stats = image_statistics(self.image)
        self.stats.setText(f"Selected area: {np.count_nonzero(mask) / mask.size:.1%}\n"
                           f"Image brightness: min {stats['minimum']} · max {stats['maximum']} · peak {stats['peak']}")
        self.histogram.darkness, self.histogram.ceiling = settings["darkness"], settings["gray_ceiling"]
        self.histogram.update()
        self.update_preview_hint()

    def apply_and_analyze(self):
        self.analyze_now = True
        self.accept()

    def reset_adjustments(self):
        for spin, key in ((self.darkness, "darkness"), (self.similarity, "gray_similarity"),
                          (self.ceiling, "gray_ceiling"), (self.brightness, "brightness"), (self.contrast, "contrast")):
            spin.setValue(PROCESSING_DEFAULTS[key])
        for combo, key in ((self.strategy, "crop_strategy"), (self.mask_mode, "mask_mode"),
                           (self.filter, "ocr_filter"), (self.polarity, "ocr_polarity")):
            combo.setCurrentIndex(combo.findData(PROCESSING_DEFAULTS[key]))
        self.kernel.setCurrentText(str(PROCESSING_DEFAULTS["filter_kernel"]))
        for checkbox, key in ((self.adaptive, "adaptive_threshold"), (self.uppercase, "uppercase_only"), (self.rotate, "auto_rotate")):
            checkbox.setChecked(PROCESSING_DEFAULTS[key])
        self.refresh_preview()
