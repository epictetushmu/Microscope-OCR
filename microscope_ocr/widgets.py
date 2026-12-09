"""Zoomable image workspace and desktop preferences."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGraphicsScene, QGraphicsView, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)
from .processing import PROCESSING_DEFAULTS

DEFAULT_SETTINGS = dict(camera_source="0", resolution="1280 × 720", auto_crop=True,
                        auto_analyze_capture=False,
                        inspection_mode="chip", resistor_kind="THT", resistor_bands=4,
                        model_mode="FastSAM", model_path="", confidence=0.4,
                        image_size=640, device="auto", **PROCESSING_DEFAULTS)


class ImageView(QGraphicsView):
    region_changed = pyqtSignal(object)

    def __init__(self, placeholder="No image selected", parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setBackgroundBrush(QColor("#10151d"))
        self.setMinimumSize(180, 130)
        self.item = None
        self.selection = None
        self.region = None
        self.selecting = False
        self.origin = None
        self.auto_fit = True
        self.empty = QLabel(placeholder, self.viewport())
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)
        self.empty.setStyleSheet("color: #8492a8; font-size: 15px; background: transparent; padding: 28px;")
        self.empty.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def set_image(self, image: np.ndarray, *, reset=True):
        if image.ndim == 2:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        height, width = rgb.shape[:2]
        qimage = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimage)
        first = self.item is None
        if first:
            self.item = self.scene().addPixmap(pixmap)
        else:
            self.item.setPixmap(pixmap)
        self.scene().setSceneRect(QRectF(0, 0, width, height))
        self.empty.hide()
        if reset or first:
            self.clear_region()
            self.fit_image()

    def clear_image(self):
        self.scene().clear()
        self.item = self.selection = self.region = None
        self.empty.show()

    def fit_image(self):
        self.auto_fit = True
        if self.item is not None:
            self.resetTransform()
            self.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)

    def actual_size(self):
        self.auto_fit = False
        self.resetTransform()

    def set_selection_mode(self, enabled):
        self.selecting = enabled
        self.setDragMode(QGraphicsView.DragMode.NoDrag if enabled else QGraphicsView.DragMode.ScrollHandDrag)
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.OpenHandCursor)

    def clear_region(self):
        if self.selection is not None:
            self.scene().removeItem(self.selection)
        self.selection = self.region = self.origin = None
        self.region_changed.emit(None)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.empty.setGeometry(self.viewport().rect())
        if self.auto_fit and self.item is not None:
            self.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event):
        if self.item is None:
            return
        self.auto_fit = False
        factor = 1.18 if event.angleDelta().y() > 0 else 1 / 1.18
        scale = self.transform().m11() * factor
        if 0.02 <= scale <= 30:
            self.scale(factor, factor)

    def mousePressEvent(self, event):
        if self.selecting and self.item is not None and event.button() == Qt.MouseButton.LeftButton:
            self.clear_region()
            self.origin = self.mapToScene(event.position().toPoint())
            pen = QPen(QColor("#71e6bf"), 2)
            pen.setCosmetic(True)
            self.selection = self.scene().addRect(QRectF(self.origin, self.origin), pen, QColor(113, 230, 191, 30))
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.selecting and self.origin is not None:
            rectangle = QRectF(self.origin, self.mapToScene(event.position().toPoint())).normalized()
            self.selection.setRect(rectangle.intersected(self.sceneRect()))
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.selecting and self.origin is not None:
            rectangle = self.selection.rect()
            self.origin = None
            if rectangle.width() >= 8 and rectangle.height() >= 8:
                self.region = (max(0, int(rectangle.left())), max(0, int(rectangle.top())),
                               min(int(self.sceneRect().width()), int(rectangle.right())),
                               min(int(self.sceneRect().height()), int(rectangle.bottom())))
                self.region_changed.emit(self.region)
            else:
                self.clear_region()
            return
        super().mouseReleaseEvent(event)


def camera_sources():
    sources = []
    for path in sorted(Path("/sys/class/video4linux").glob("video*")):
        try:
            number = path.name.removeprefix("video")
            sources.append((number, f"{number} · {(path / 'name').read_text().strip()}"))
        except OSError:
            continue
    return sources or [(str(index), f"Camera {index}") for index in range(3)]


class SettingsDialog(QDialog):
    def __init__(self, values, library_path, parent=None):
        super().__init__(parent)
        self.original_values = dict(values)
        self.setWindowTitle("Workspace settings")
        self.setMinimumWidth(580)
        layout = QVBoxLayout(self)
        title = QLabel("Make it fit your workbench")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        form = QFormLayout()
        form.setSpacing(14)
        layout.addLayout(form)
        self.camera = QComboBox()
        self.camera.setEditable(True)
        for source, label in camera_sources():
            self.camera.addItem(label, source)
        matching = next((i for i in range(self.camera.count()) if self.camera.itemData(i) == values["camera_source"]), -1)
        if matching >= 0:
            self.camera.setCurrentIndex(matching)
        else:
            self.camera.setEditText(values["camera_source"])
        form.addRow("Camera device", self.camera)
        self.resolution = QComboBox()
        self.resolution.addItems(["640 × 480", "1280 × 720", "1920 × 1080"])
        self.resolution.setCurrentText(values["resolution"])
        form.addRow("Requested camera resolution", self.resolution)
        self.auto_crop = QCheckBox("Locate and straighten the chip before reading")
        self.auto_crop.setChecked(values["auto_crop"])
        form.addRow("Automatic crop", self.auto_crop)
        self.mode = QComboBox()
        self.mode.addItems(["FastSAM", "YOLOE-26", "Custom trained YOLO"])
        self.mode.setCurrentText(values["model_mode"])
        form.addRow("Segmentation model", self.mode)
        model_row = QWidget()
        row = QHBoxLayout(model_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.model = QLineEdit(values["model_path"])
        self.model.setPlaceholderText("Custom .pt weights")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse_model)
        row.addWidget(self.model, 1)
        row.addWidget(browse)
        form.addRow("Custom model file", model_row)
        self.confidence = QDoubleSpinBox()
        self.confidence.setRange(0.01, 1)
        self.confidence.setSingleStep(0.05)
        self.confidence.setValue(values["confidence"])
        form.addRow("Minimum mask confidence", self.confidence)
        self.image_size = QComboBox()
        self.image_size.addItems(["640", "1024", "1280"])
        self.image_size.setCurrentText(str(values["image_size"]))
        form.addRow("Segmentation input size", self.image_size)
        self.device = QComboBox()
        self.device.addItem("Automatic", "auto")
        self.device.addItem("CPU", "cpu")
        self.device.addItem("GPU 0 (requires CUDA)", "0")
        self.device.setCurrentIndex(max(0, self.device.findData(values["device"])))
        form.addRow("Compute device", self.device)
        hint = QLabel("FastSAM selects a likely chip by shape and appearance. YOLOE-26 prompting is experimental.\n"
                      "Part numbers are OCR suggestions: check the marking before using them.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        layout.addWidget(hint)
        location = QLabel(f"Your local library\n{library_path}")
        location.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        location.setObjectName("muted")
        layout.addWidget(location)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select trained segmentation weights", "", "Model weights (*.pt)")
        if path:
            self.model.setText(path)
            self.mode.setCurrentText("Custom trained YOLO")

    def values(self):
        text = self.camera.currentText()
        source = self.camera.currentData() if text == self.camera.itemText(self.camera.currentIndex()) else text
        return {**self.original_values, "camera_source": source or "0", "resolution": self.resolution.currentText(),
                "auto_crop": self.auto_crop.isChecked(), "model_mode": self.mode.currentText(),
                "model_path": self.model.text().strip(), "confidence": self.confidence.value(),
                "image_size": int(self.image_size.currentText()), "device": self.device.currentData()}
