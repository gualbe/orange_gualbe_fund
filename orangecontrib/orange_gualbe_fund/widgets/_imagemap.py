# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Mapa de imágenes: miniaturas donde caben y puntos donde no, con zoom y selección."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from AnyQt.QtCore import QObject, QPointF, QRectF, QSize, Qt, Signal
from AnyQt.QtGui import QColor, QImageReader, QPainter, QPalette, QPen, QPixmap, QPolygonF
from AnyQt.QtWidgets import QToolTip, QWidget

from ._common import GREY, ORANGE

LARGEST = 160                     # lado con el que se guardan las miniaturas
KEPT = 1500
MAX_ZOOM = 400.
MARGIN = 12


def read_thumbnail(path, side=LARGEST):
    """La imagen reducida, o ``None``. En los formatos que lo permiten no la abre entera."""
    reader = QImageReader(path)
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid() and max(size.width(), size.height()) > side:
        small = size.scaled(side, side, Qt.AspectRatioMode.KeepAspectRatio)
        reader.setScaledSize(QSize(max(small.width(), 1), max(small.height(), 1)))
    image = reader.read()
    if image.isNull():
        return None
    if max(image.width(), image.height()) > side:
        image = image.scaled(side, side, Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
    return image


class _Thumbnails(QObject):
    """Las lee en otros hilos y solo mientras se sigan viendo."""
    arrived = Signal(str, object)

    def __init__(self, parent):
        super().__init__(parent)
        self.pool = ThreadPoolExecutor(2, thread_name_prefix="fund-thumbnails")
        self.ready, self.asked, self.wanted = OrderedDict(), set(), frozenset()
        self.arrived.connect(self._keep)

    def want(self, paths):
        self.wanted = frozenset(paths)
        for p in paths:
            if p in self.ready:
                self.ready.move_to_end(p)
            elif p not in self.asked and self.pool is not None:
                self.asked.add(p)
                self.pool.submit(self._read, p)

    def _read(self, path):
        try:
            self.arrived.emit(path, read_thumbnail(path) if path in self.wanted else False)
        except RuntimeError:                     # el mapa ya no existe
            pass

    def _keep(self, path, image):
        self.asked.discard(path)
        if image is False:
            return
        self.ready[path] = None if image is None else QPixmap.fromImage(image)
        while len(self.ready) > max(KEPT, len(self.wanted)):
            self.ready.popitem(last=False)

    def shutdown(self):
        pool, self.pool, self.wanted = self.pool, None, frozenset()
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


class ImageMap(QWidget):
    """``selected``: posiciones elegidas. ``selection_changed`` solo avisa de lo que hace el
    usuario."""
    selection_changed = Signal()

    def __init__(self):
        super().__init__()
        self.side = 64
        self.thumbnails = _Thumbnails(self)
        self.thumbnails.arrived.connect(self._arrived)
        self.setMouseTracking(True)
        self.setMinimumSize(200, 160)
        self.clear()

    def clear(self):
        self.show_images(np.zeros((0, 2)), [], [])

    def show_images(self, points, files, tips, colors=None):
        """``colors``: un color por imagen, o ``None``."""
        points = np.asarray(points, dtype=float)
        low = points.min(axis=0) if len(points) else np.zeros(2)
        span = points.max(axis=0) - low if len(points) else np.zeros(2)
        size = span.max() if len(points) and span.max() > 0 else 1.
        # el lado mayor va de 0 a 1 y la proporción se respeta: las distancias son lo que se mira
        self.points = (points - low - span / 2) / size + .5
        self.points[:, 1] = 1 - self.points[:, 1]
        self.extent = np.maximum(span / size, 1e-6)
        self.files, self.tips, self.colors = list(files), list(tips), colors
        self.selected = np.zeros(len(points), dtype=bool)
        self.order = np.random.default_rng(0).permutation(len(points))
        self.start = self.band = self.moving = None
        self.placed, self.scene = [], None
        self.reset_view()

    def set_colors(self, colors):
        self.colors = colors
        self._redo()

    def set_side(self, side):
        self.side = side
        self._redo()

    def reset_view(self):
        self.zoom, self.center = 1., np.array([.5, .5])
        self._redo()

    def _redo(self):
        self.scene = None
        self.update()

    def _arrived(self, path, image):
        if image is not False:
            self._redo()

    # - geometría -
    def _scale(self):
        room = np.array([self.width(), self.height()]) - 2 * MARGIN - self.side
        return max(float((np.maximum(room, 40) / self.extent).min()), 1e-6) * self.zoom

    def _screen(self):
        return (self.points - self.center) * self._scale() + \
            np.array([self.width(), self.height()]) / 2

    def _arrange(self):
        """Qué imágenes van en miniatura, sin que se tapen, y cuáles como punto."""
        self.at = at = self._screen()
        half = self.side / 2
        seen = ((at > -half) & (at < np.array([self.width(), self.height()]) + half)).all(axis=1)
        order = self.order[seen[self.order]]
        if not len(order):
            return [], order
        # una por casilla como mucho, y de esas, las que no pisen a otra ya puesta
        cells = np.floor(at[order] / self.side).astype(np.int64)
        _, first = np.unique(cells[:, 0] * 1000003 + cells[:, 1], return_index=True)
        placed, where = [], np.zeros((0, 2))
        for i in order[np.sort(first)]:
            if not len(where) or (np.abs(where - at[i]).max(axis=1) >= self.side + 3).all():
                placed.append(int(i))
                where = np.vstack([where, at[i]])
        return placed, order[~np.isin(order, placed)]

    def _rect(self, i):
        """El hueco de la miniatura o, si ya está leída, su contorno justo."""
        image, side = self.thumbnails.ready.get(self.files[i]), float(self.side)
        w = h = side * (.5 if image is None else 1)
        if image is not None:
            most = max(image.width(), image.height(), 1)
            w, h = max(side * image.width() / most, 6), max(side * image.height() / most, 6)
        x, y = self.at[i]
        return QRectF(x - w / 2, y - h / 2, w, h)

    def _color(self, i):
        if self.colors is None:
            return QColor(ORANGE if self.selected[i] else GREY)
        return self.colors[i]

    # - dibujo -
    def _render(self):
        ratio = self.devicePixelRatioF()
        scene = QPixmap(max(int(self.width() * ratio), 1), max(int(self.height() * ratio), 1))
        scene.setDevicePixelRatio(ratio)
        scene.fill(self.palette().color(QPalette.ColorRole.Base))
        self.placed, dots = self._arrange()
        self.thumbnails.want([self.files[i] for i in self.placed])
        p = QPainter(scene)
        p.setRenderHints(QPainter.RenderHint.Antialiasing
                         | QPainter.RenderHint.SmoothPixmapTransform)
        some = self.selected.any()
        if len(dots):
            groups = {}
            # los que caen en el mismo sitio se dibujan una vez, y los elegidos encima
            grid = np.column_stack([np.round(self.at[dots] / 2), self.selected[dots]])
            _, first = np.unique(grid, axis=0, return_index=True)
            for i in dots[first]:
                groups.setdefault((bool(self.selected[i]), self._color(i).name()), []).append(
                    QPointF(*self.at[i]))
            for (chosen, name), places in sorted(groups.items()):
                color = QColor(name)
                color.setAlphaF(1. if chosen else .25 if some else .7)
                p.setPen(QPen(color, 8 if chosen else 6, cap=Qt.PenCapStyle.RoundCap))
                p.drawPoints(QPolygonF(places))
        for i in self.placed:
            rect, image = self._rect(i), self.thumbnails.ready.get(self.files[i])
            p.setOpacity(1. if self.selected[i] or not some else .35)
            if image is None:
                p.fillRect(rect, self._color(i))
            else:
                p.drawPixmap(rect, image, QRectF(image.rect()))
            chosen = self.selected[i]
            if chosen or self.colors is not None:
                p.setPen(QPen(self._color(i), 5 if chosen else 2.5))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(rect)
        p.end()
        return scene

    def paintEvent(self, event):
        if self.scene is None:
            self.scene = self._render()
        p = QPainter(self)
        p.drawPixmap(0, 0, self.scene)
        if self.band is not None:
            color = QColor(ORANGE)
            p.setPen(color)
            color.setAlpha(40)
            p.setBrush(color)
            p.drawRect(self.band)
        p.end()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.scene = None

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == event.Type.PaletteChange:
            self._redo()

    # - ratón -
    def image_at(self, pos):
        if self.scene is None or not len(self.points):
            return None
        for i in reversed(self.placed):
            if self._rect(i).contains(pos):
                return i
        away = np.hypot(*(self.at - [pos.x(), pos.y()]).T)
        i = int(away.argmin())
        return i if away[i] <= 6 else None

    def wheelEvent(self, event):
        turn = event.angleDelta().y()
        if turn and len(self.points):
            pos = event.position()
            here = np.array([pos.x(), pos.y()]) - np.array([self.width(), self.height()]) / 2
            before = self._scale()
            self.zoom = float(np.clip(self.zoom * 1.0015 ** turn, 1., MAX_ZOOM))
            self.center = self.center + here / before - here / self._scale()
            if self.zoom == 1:
                self.center = np.array([.5, .5])
            self._redo()
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.start = event.position()
        elif event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self.moving = event.position()

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self.moving is not None:
            step = pos - self.moving
            self.moving = pos
            self.center = np.clip(self.center - np.array([step.x(), step.y()]) / self._scale(),
                                  0, 1)
            self._redo()
        elif self.start is not None:
            if self.band is not None or (pos - self.start).manhattanLength() > 5:
                self.band = QRectF(self.start, pos).normalized()
                self.update()
        else:
            i = self.image_at(pos)
            if i is None:
                QToolTip.hideText()
            else:
                QToolTip.showText(event.globalPosition().toPoint(), self.tips[i], self)

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            self.moving = None
            return
        if self.start is None:
            return
        hit = np.zeros(len(self.points), dtype=bool)
        if self.band is not None:
            if len(hit):
                b = self.band
                x, y = self._screen().T
                hit = (x >= b.left()) & (x <= b.right()) & (y >= b.top()) & (y <= b.bottom())
        else:
            i = self.image_at(event.position())
            if i is not None:
                hit[i] = True
        self.start = self.band = None
        keys = event.modifiers()
        if keys & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier):
            hit = self.selected ^ hit
        elif keys & Qt.KeyboardModifier.ShiftModifier:
            hit = self.selected | hit
        self.select(hit)

    def select(self, chosen):
        chosen = np.asarray(chosen, dtype=bool)
        changed = not np.array_equal(chosen, self.selected)
        self.selected = chosen
        self._redo()
        if changed:
            self.selection_changed.emit()

    def shutdown(self):
        self.thumbnails.shutdown()
