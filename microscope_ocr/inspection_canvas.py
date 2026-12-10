"""One image with selectable, movable, resizable, rotatable component boxes."""

from dataclasses import replace
import math

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QFont, QPen, QPolygonF
from PyQt6.QtWidgets import QGraphicsItem

from .resistor_board import RotatedRegion
from .widgets import ImageView


class InspectionCanvas(ImageView):
    region_created = pyqtSignal(object)
    selected_changed = pyqtSignal(object)
    geometry_changed = pyqtSignal(str, object)
    add_mode_changed = pyqtSignal(bool)
    remove_requested = pyqtSignal()
    message = pyqtSignal(str)

    def __init__(self):
        super().__init__("Open a photo or capture a microscope frame.")
        self.image = None
        self.entries = []
        self.regions = {}
        self.active_id = None
        self.graphics = []
        self.adding = False
        self.drag = None

    def load_image(self, image):
        self.drag = None
        self.entries, self.regions, self.active_id = [], {}, None
        self.clear_graphics()
        self.image = image
        self.set_image(image)
        self.set_adding(False)

    def set_entries(self, entries, active_id=None):
        self.entries = entries
        self.regions = {entry.ref: entry.region for entry in entries}
        self.active_id = active_id
        self.paint_boxes()

    def clear_graphics(self):
        for item in self.graphics:
            self.scene().removeItem(item)
        self.graphics = []

    def set_adding(self, enabled):
        self.adding = bool(enabled and self.image is not None)
        self.setDragMode(self.DragMode.NoDrag if self.adding else self.DragMode.ScrollHandDrag)
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if self.adding else Qt.CursorShape.OpenHandCursor)
        self.add_mode_changed.emit(self.adding)

    def select(self, ref):
        if ref != self.active_id:
            self.active_id = ref
            self.paint_boxes()
            self.selected_changed.emit(ref)

    def rotation_point(self, region):
        corners = region.corners()
        top = (corners[0] + corners[1]) / 2
        radians = math.radians(region.angle)
        offset = np.array([math.sin(radians), -math.cos(radians)]) * (26 / max(.02, self.transform().m11()))
        point = top + offset
        if self.viewport().rect().adjusted(9, 9, -9, -9).contains(self.mapFromScene(QPointF(*point))):
            return point
        return (corners[2] + corners[3]) / 2 - offset

    def paint_boxes(self):
        self.clear_graphics()
        for entry in self.entries:
            region = self.regions.get(entry.ref, entry.region)
            selected = entry.ref == self.active_id
            color = QColor("#68e1bf" if entry.confirmed else "#f2ba6e")
            pen = QPen(color, 3 if selected else 2)
            pen.setCosmetic(True)
            corners = region.corners()
            polygon = self.scene().addPolygon(QPolygonF([QPointF(*point) for point in corners]), pen,
                QBrush(QColor(113, 230, 191, 20) if selected else QColor(0, 0, 0, 0)))
            polygon.setZValue(2)
            self.graphics.append(polygon)
            font = QFont("DejaVu Sans", 9, QFont.Weight.DemiBold)
            label = self.scene().addSimpleText(entry.label(), font)
            bounds = label.boundingRect().adjusted(0, 0, 12, 4)
            background = self.scene().addRect(bounds, QPen(Qt.PenStyle.NoPen), QBrush(QColor("#16212b")))
            background.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            scale = max(.02, self.transform().m11())
            x = max(0., min(float(corners[:, 0].min()), self.sceneRect().right() - bounds.width() / scale))
            y = float(corners[:, 1].min()) - (bounds.height() + 4) / scale
            background.setPos(x, max(self.sceneRect().top(), y))
            background.setZValue(7 if selected else 4)
            label.setParentItem(background)
            label.setPos(6, 2)
            label.setBrush(color)
            self.graphics.append(background)
            if selected:
                handle_pen = QPen(QColor("#e5ecf5"), 1)
                handle_pen.setCosmetic(True)
                for point in corners:
                    handle = self.scene().addRect(QRectF(-4, -4, 8, 8), handle_pen, QBrush(color))
                    handle.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                    handle.setPos(QPointF(*point))
                    handle.setZValue(5)
                    self.graphics.append(handle)
                rotation = self.rotation_point(region)
                edge_centers = ((corners[0] + corners[1]) / 2, (corners[2] + corners[3]) / 2)
                anchor = min(edge_centers, key=lambda point: np.linalg.norm(point - rotation))
                line = self.scene().addLine(*anchor, *rotation, pen)
                line.setZValue(5)
                self.graphics.append(line)
                handle = self.scene().addEllipse(QRectF(-6, -6, 12, 12), handle_pen, QBrush(QColor("#e5ecf5")))
                handle.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                handle.setPos(QPointF(*rotation))
                handle.setZValue(8)
                self.graphics.append(handle)

    def handle_at(self, point, region):
        viewport = self.mapFromScene(QPointF(*point))
        candidates = [("rotate", self.rotation_point(region))]
        candidates.extend((f"corner{index}", corner) for index, corner in enumerate(region.corners()))
        for role, candidate in candidates:
            handle = self.mapFromScene(QPointF(*candidate))
            if math.hypot(viewport.x() - handle.x(), viewport.y() - handle.y()) <= 11:
                return role
        return None

    def hit_box(self, point):
        for entry in reversed(self.entries):
            region = self.regions[entry.ref]
            if QPolygonF([QPointF(*p) for p in region.corners()]).containsPoint(QPointF(*point), Qt.FillRule.OddEvenFill):
                return entry.ref
        return None

    def change_region(self, ref, region, *, emit=True):
        if self.image is None or not region.inside(self.image):
            self.message.emit("Keep every corner of the rotated box inside the image.")
            return False
        self.regions[ref] = region
        self.paint_boxes()
        if emit:
            self.geometry_changed.emit(ref, region)
        return True

    def mousePressEvent(self, event):
        if self.image is None or event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        mapped = self.mapToScene(event.position().toPoint())
        point = np.array([mapped.x(), mapped.y()])
        role = self.handle_at(point, self.regions[self.active_id]) if self.active_id in self.regions else None
        hit = self.active_id if role else self.hit_box(point)
        if hit:
            self.select(hit)
            self.drag = (role or "move", hit, point, self.regions[hit])
            event.accept()
            return
        if self.adding and self.sceneRect().contains(mapped):
            self.clear_region()
            self.origin = mapped
            pen = QPen(QColor("#71e6bf"), 2)
            pen.setCosmetic(True)
            self.selection = self.scene().addRect(QRectF(mapped, mapped), pen, QBrush(QColor(113, 230, 191, 25)))
            event.accept()
            return
        return super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        mapped = self.mapToScene(event.position().toPoint())
        point = np.array([mapped.x(), mapped.y()])
        if self.origin is not None:
            self.selection.setRect(QRectF(self.origin, mapped).normalized().intersected(self.sceneRect()))
            return
        if self.drag:
            role, ref, start, old = self.drag
            try:
                if role == "rotate":
                    center = np.array([old.cx, old.cy])
                    start_angle = math.atan2(*(start - center)[::-1])
                    angle = old.angle + math.degrees(math.atan2(*(point - center)[::-1]) - start_angle)
                    if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                        angle = round(angle / 15) * 15
                    region = replace(old, angle=(angle + 180) % 360 - 180)
                elif role == "move":
                    delta = point - start
                    corners = old.corners()
                    h, w = self.image.shape[:2]
                    delta = np.clip(delta, -corners.min(axis=0), np.array([w, h]) - corners.max(axis=0))
                    region = replace(old, cx=old.cx + delta[0], cy=old.cy + delta[1])
                else:
                    index = int(role[-1])
                    radians = math.radians(old.angle)
                    rotate = np.array([[math.cos(radians), -math.sin(radians)], [math.sin(radians), math.cos(radians)]])
                    local = (point - (old.cx, old.cy)) @ rotate
                    opposite = np.array([[-old.width / 2, -old.height / 2], [old.width / 2, -old.height / 2],
                                         [old.width / 2, old.height / 2], [-old.width / 2, old.height / 2]])[(index + 2) % 4]
                    center = (local + opposite) / 2 @ rotate.T + (old.cx, old.cy)
                    size = np.abs(local - opposite)
                    region = RotatedRegion(*center, *size, old.angle)
                self.change_region(ref, region, emit=False)
            except ValueError:
                pass
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.origin is not None:
            rectangle = self.selection.rect()
            self.clear_region()
            if rectangle.width() >= 8 and rectangle.height() >= 8:
                region = RotatedRegion.from_roi((rectangle.left(), rectangle.top(), rectangle.right(), rectangle.bottom()))
                self.set_adding(False)
                self.region_created.emit(region)
            return
        if self.drag and event.button() == Qt.MouseButton.LeftButton:
            _, ref, _, previous = self.drag
            self.drag = None
            if self.regions[ref] != previous:
                self.geometry_changed.emit(ref, self.regions[ref])
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.active_id:
            self.remove_requested.emit()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        super().wheelEvent(event)
        self.paint_boxes()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "graphics"):
            self.paint_boxes()

    def fit_image(self):
        super().fit_image()
        if hasattr(self, "graphics"):
            self.paint_boxes()

    def actual_size(self):
        super().actual_size()
        self.paint_boxes()
