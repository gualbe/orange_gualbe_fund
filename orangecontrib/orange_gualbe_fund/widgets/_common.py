# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Piezas comunes de los widgets: formatos, tablas ordenables, gráficos y ajustes."""
import copy
import html
import math
import numbers

import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import QAbstractTableModel, QModelIndex, QRectF, QSize, Qt, Signal
from AnyQt.QtGui import QColor, QPalette, QPen
from AnyQt.QtWidgets import (QAbstractItemView, QApplication, QFrame, QHeaderView, QLabel, QScrollArea,
                             QSizePolicy, QStyle, QStyledItemDelegate, QTableView, QVBoxLayout,
                             QWidget)

from Orange.widgets.visualize.utils.plotutils import PlotWidget

from ..i18n import get_language, tr

GREEN, BLUE, ORANGE, RED, GREY = "#5B9A2B", "#2F6DB5", "#D9822B", "#C23B3B", "#8A8A8A"


# -- formatos -------------------------------------------------------------------------

def num(value, digits=2):
    """Número con ``digits`` decimales, separador de miles y la coma del idioma activo."""
    if value is None or not math.isfinite(value):
        return "–"
    text = "{:,.{}f}".format(value, digits)
    if get_language() == "es":
        text = text.translate(str.maketrans(",.", ".,"))
    return text.replace("-", "−")


def short(value, digits=3):
    """Número con ``digits`` cifras significativas, sin notación científica."""
    if value is None or not math.isfinite(value):
        return "–"
    if not value:
        return "0"
    return num(value, max(digits - 1 - int(math.floor(math.log10(abs(value)))), 0))


def plain(value, digits=6):
    """Como ``short``, sin los ceros que sobran: 0,0003."""
    out = short(value, digits)
    point = "," if get_language() == "es" else "."
    return out.rstrip("0").rstrip(point) if point in out and value % 1 else num(value, 0)


def parameters(value):
    """Número de parámetros de un modelo: 56 M, 1,2 mil M."""
    if not value:
        return "–"
    for top, unit in ((1e9, " B" if get_language() == "en" else " mil M"), (1e6, " M"),
                      (1e3, " k")):
        if value >= top:
            return num(value / top, 0 if value >= 100 * top else 1) + unit
    return num(value, 0)


def count(value):
    """Número redondo y breve para los ejes: 100k, 1M."""
    for top, unit in ((1e6, "M"), (1e3, "k")):
        if value >= top:
            return num(value / top, 0) + unit
    return num(value, 0)


def percent(value, digits=0):
    return "–" if value is None or not math.isfinite(value) else num(100 * value, digits) + " %"


def seconds(value):
    if value is None or not math.isfinite(value):
        return "–"
    if value < .0995:
        return short(1000 * value, 2) + " ms"
    if value < 99.5:
        return short(value, 2) + " s"
    if value < 5970:
        return short(value / 60, 2) + " min"
    return short(value / 3600, 2) + " h"


def size(value):
    if value is None:
        return ""
    if not value:
        return "0 kB"
    if value >= 1e9:
        return num(value / 1e9, 1) + " GB"
    return num(value / 1e6, 0 if value >= 1e7 else 1) + " MB" if value >= 1e5 \
        else short(max(value / 1000, .1), 2) + " kB"


def esc(text):
    return html.escape(str(text))


def is_dark(widget):
    return widget.palette().color(QPalette.ColorRole.Base).lightness() < 128


# -- tabla ----------------------------------------------------------------------------

class Column:
    """Columna de ``RowsTable``. ``value(fila)`` ordena; ``text(fila)`` se enseña.

    ``bar(fila)`` -> ``Bar`` dibuja además una barra o un intervalo; ``color(fila)`` colorea
    el texto; ``tip(fila)`` es la ayuda de la celda y ``about``, la de la cabecera.
    """

    def __init__(self, title, value, text=None, right=None, tip=None, color=None, bar=None,
                 about="", width=None):
        self.title, self.value, self.about, self.width = title, value, about, width
        self.text = text or (lambda r: "" if value(r) is None else str(value(r)))
        self.right, self.tip, self.color, self.bar = right, tip, color, bar


class Bar:
    """Lo que se pinta en una celda; posiciones de 0 a 1.

    ``fill``: barra desde el principio. ``span``: banda del intervalo. ``mark``: raya.
    """

    def __init__(self, fill=None, span=None, mark=None, color=GREEN, inner=None):
        self.fill, self.span, self.mark, self.color, self.inner = fill, span, mark, color, inner


BAR_ROLE = Qt.ItemDataRole.UserRole + 1


class RowsModel(QAbstractTableModel):
    def __init__(self, columns, key=id, parent=None):
        super().__init__(parent)
        self.columns, self.key = columns, key
        self.rows = []
        self.order = (-1, Qt.SortOrder.AscendingOrder)

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or index.row() >= len(self.rows):
            return None
        row, c = self.rows[index.row()], self.columns[index.column()]
        if role == Qt.ItemDataRole.DisplayRole:
            return c.text(row)
        if role == Qt.ItemDataRole.ToolTipRole:
            return c.tip(row) if c.tip is not None else c.text(row) or None
        if role == Qt.ItemDataRole.TextAlignmentRole:
            right = c.right if c.right is not None else isinstance(c.value(row), numbers.Real)
            side = Qt.AlignmentFlag.AlignRight if right else Qt.AlignmentFlag.AlignLeft
            return int(side | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.ForegroundRole and c.color is not None:
            color = c.color(row)
            return None if color is None else QColor(color)
        if role == BAR_ROLE and c.bar is not None:
            return c.bar(row)
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation != Qt.Orientation.Horizontal or section >= len(self.columns):
            return None
        c = self.columns[section]
        if role == Qt.ItemDataRole.DisplayRole:
            return tr(c.title) if c.title else ""
        if role == Qt.ItemDataRole.ToolTipRole and c.about:
            return tr(c.about)
        return None

    def set_rows(self, rows):
        self.beginResetModel()
        self.rows = list(rows)
        self._sort()
        self.endResetModel()

    def sort(self, column, order=Qt.SortOrder.AscendingOrder):
        self.order = (column, order)
        self.layoutAboutToBeChanged.emit()
        old = self.persistentIndexList()
        where = {id(self.rows[i.row()]): i for i in old}
        kept = [self.rows[i.row()] for i in old]
        self._sort()
        place = {id(r): n for n, r in enumerate(self.rows) if id(r) in where}
        self.changePersistentIndexList(
            old, [self.index(place[id(r)], i.column()) for r, i in zip(kept, old)])
        self.layoutChanged.emit()

    def _sort(self):
        column, order = self.order
        if not 0 <= column < len(self.columns):
            return
        value = self.columns[column].value
        missing = lambda v: v is None or (isinstance(v, float) and v != v)
        known = [r for r in self.rows if not missing(value(r))]
        rest = [r for r in self.rows if missing(value(r))]        # siempre al final
        clean = lambda r: value(r).lower() if isinstance(value(r), str) else value(r)
        known.sort(key=clean, reverse=order == Qt.SortOrder.DescendingOrder)
        self.rows = known + rest


class BarDelegate(QStyledItemDelegate):
    """Pinta la barra o el intervalo de la celda debajo de su texto."""

    def paint(self, painter, option, index):
        bar = index.data(BAR_ROLE)
        if bar is None:
            super().paint(painter, option, index)
            return
        self.initStyleOption(option, index)
        text, option.text = option.text, ""
        style = option.widget.style() if option.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, option, painter, option.widget)
        painter.save()
        painter.setRenderHint(painter.RenderHint.Antialiasing)
        area = QRectF(option.rect).adjusted(6, 0, -6, 0)
        if text:
            painter.setPen(option.palette.color(
                QPalette.ColorRole.HighlightedText
                if option.state & QStyle.StateFlag.State_Selected else QPalette.ColorRole.Text))
            wide = max(option.fontMetrics.horizontalAdvance("0") * 8, 46)
            painter.drawText(QRectF(area.x(), area.y(), wide, area.height()),
                             int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                             text)
            area.setLeft(area.left() + wide + 8)
        middle, x = area.center().y(), lambda v: area.left() + area.width() * min(max(v, 0), 1)
        color = QColor(bar.color)
        soft = QColor(color)
        soft.setAlpha(70)
        rail = QColor(option.palette.color(QPalette.ColorRole.Text))
        rail.setAlpha(28)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(rail)
        painter.drawRoundedRect(QRectF(area.left(), middle - 1, area.width(), 2), 1, 1)
        for span, brush, high in ((bar.span, soft, 10), (bar.inner, soft, 10)):
            if span is not None:
                painter.setBrush(brush)
                painter.drawRoundedRect(QRectF(x(span[0]), middle - high / 2,
                                               max(x(span[1]) - x(span[0]), 2), high), 3, 3)
        if bar.fill is not None:
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(area.left(), middle - 4,
                                           max(x(bar.fill) - area.left(), 2), 8), 3, 3)
        if bar.mark is not None:
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(x(bar.mark) - 2, middle - 7, 4, 14), 2, 2)
        painter.restore()

    def sizeHint(self, option, index):
        hint = super().sizeHint(option, index)
        return QSize(max(hint.width(), 150), hint.height()) \
            if index.data(BAR_ROLE) is not None else hint


class RowsTable(QTableView):
    """Tabla de solo lectura, ordenable, que elige filas enteras y las recuerda por clave."""
    changed = Signal()             # ha cambiado la selección
    activated_row = Signal(object)

    def __init__(self, columns, key=id, multiple=True, parent=None):
        super().__init__(parent)
        self.rows_model = RowsModel(columns, key, self)
        self.setModel(self.rows_model)
        self.setItemDelegate(BarDelegate(self))
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection if multiple
                              else QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 8)
        head = self.horizontalHeader()
        head.setSortIndicatorShown(True)
        head.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        head.setHighlightSections(False)
        head.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        head.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        head.setStretchLastSection(True)
        self.setSortingEnabled(True)
        self._quiet = self._sized = False
        self.selectionModel().selectionChanged.connect(lambda *_: self._told())
        self.doubleClicked.connect(lambda i: self.activated_row.emit(self.rows_model.rows[i.row()]))

    def _told(self):
        if not self._quiet:
            self.changed.emit()

    def set_rows(self, rows, keep=None, still=False):
        """Cambia las filas y conserva la selección (o elige las claves ``keep``). Con ``still``
        no se desplaza hasta ella: arriba sigue la misma fila, aunque entren otras antes."""
        top, across = self.rowAt(0), self.horizontalScrollBar().value()
        top = self.rows_model.key(self.rows_model.rows[top]) if top > 0 else None
        keys = set(self.selected_keys() if keep is None else keep)
        self._quiet = True
        self.rows_model.set_rows(rows)
        self.select_keys(keys)
        if still:
            self.updateGeometries()
            place = next((n for n, r in enumerate(self.rows_model.rows)
                          if self.rows_model.key(r) == top), 0)
            self.scrollTo(self.rows_model.index(place, 0),
                          QAbstractItemView.ScrollHint.PositionAtTop)
            self.horizontalScrollBar().setValue(across)
        self._quiet = False
        if rows and not self._sized:
            self._sized = True
            self.fit_columns()

    def fit_columns(self):
        # si la última ya está estirada, se quedaría con ese ancho y no cabrían las demás
        head = self.horizontalHeader()
        head.setStretchLastSection(False)
        for i, c in enumerate(self.rows_model.columns):
            if c.width:
                self.setColumnWidth(i, c.width)
            else:
                self.resizeColumnToContents(i)
                self.setColumnWidth(i, min(self.columnWidth(i) + 8, 300))
        head.setStretchLastSection(True)

    def selected(self):
        return [self.rows_model.rows[i.row()]
                for i in sorted(self.selectionModel().selectedRows(), key=lambda i: i.row())]

    def selected_keys(self):
        return [self.rows_model.key(r) for r in self.selected()]

    def select_keys(self, keys):
        from AnyQt.QtCore import QItemSelection, QItemSelectionModel
        keys, chosen, last = set(keys), QItemSelection(), self.model().columnCount() - 1
        first = None
        for n, r in enumerate(self.rows_model.rows):
            if self.rows_model.key(r) in keys:
                chosen.select(self.model().index(n, 0), self.model().index(n, last))
                first = n if first is None else first
        self.selectionModel().select(
            chosen, QItemSelectionModel.SelectionFlag.ClearAndSelect
            | QItemSelectionModel.SelectionFlag.Rows)
        if first is not None:
            self.scrollTo(self.model().index(first, 0))

    def retranslate(self):
        self.rows_model.headerDataChanged.emit(
            Qt.Orientation.Horizontal, 0, len(self.rows_model.columns) - 1)
        self.viewport().update()


# -- gráficos -------------------------------------------------------------------------

class LogAxis(pg.AxisItem):
    """Eje logarítmico cuyas marcas llevan unidades (``text`` recibe el valor real)."""

    def __init__(self, orientation, text):
        super().__init__(orientation)
        self.text = text

    def tickValues(self, low, high, _):
        steps = (1,) if high - low > 3 else (1, 3) if high - low > 1.2 else (1, 2, 5)
        out = [math.log10(s) + d for d in range(math.floor(low), math.ceil(high) + 1)
               for s in steps]
        return [(1, [v for v in out if low <= v <= high])]

    def tickStrings(self, values, scale, spacing):
        return [self.text(10 ** v) for v in values]


class NumberAxis(pg.AxisItem):
    """Eje lineal con la coma decimal del idioma activo."""

    def tickStrings(self, values, scale, spacing):
        digits = max(0, math.ceil(-math.log10(spacing))) if spacing > 0 else 0
        return [num(v * scale, digits) for v in values]


class Plot(PlotWidget):
    """Gráfico con el título fuera (``framed()``): dentro, uno largo ensancha el dibujo y lo
    corta."""

    def framed(self):
        self.heading = Note()
        self.heading.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        frame = QWidget()
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self.heading)
        lay.addWidget(self, 1)
        return frame

    def set_heading(self, text, color=GREY):
        self.heading.setText("<span style='color:%s'>%s</span>" % (color, text) if text else "")


def plot(left=None, bottom=None, mouse=False):
    axes = {k: v for k, v in (("left", left or NumberAxis("left")),
                              ("bottom", bottom or NumberAxis("bottom"))) if v is not None}
    out = Plot(axisItems=axes)
    out.setMouseEnabled(mouse, mouse)
    out.hideButtons()
    out.setMenuEnabled(False)
    out.showGrid(True, True, .12)
    return out


def dots(x, y, color, diameter=8, alpha=150, data=None, tip=None, outline=None, symbol="o"):
    fill = QColor(color)
    fill.setAlpha(alpha)
    return pg.ScatterPlotItem(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float), size=diameter,
        brush=pg.mkBrush(fill), pen=pg.mkPen(outline) if outline else pg.mkPen(None),
        data=data, hoverable=tip is not None, symbol=symbol,
        tip=None if tip is None else (lambda x, y, data: tip(data)))


class PointNames:
    """Nombres junto a los puntos de un gráfico, sin pisarse mientras haya sitio.

    Se recolocan al cambiar el tamaño: cada uno prueba ocho sitios y se queda con el que menos
    tapa, en varias vueltas para que los primeros cedan el suyo a los que tienen menos.
    """
    # ancla del texto y separación del punto en píxeles
    PLACES = ((.5, 1, 0, -5), (.5, 0, 0, 5), (0, .5, 7, 0), (1, .5, -7, 0),
              (0, 1, 4, -2), (1, 1, -4, -2), (0, 0, 4, 2), (1, 0, -4, 2))

    def __init__(self, p):
        self.p, self.items = p, []
        p.getViewBox().sigResized.connect(self.arrange)

    def set(self, xs, ys, names):
        """Llamar tras ``p.clear()`` y con los límites de los ejes ya puestos."""
        ink = QColor(self.p.palette().color(QPalette.ColorRole.Text))
        self.items = []
        for x, y, name in zip(xs, ys, names):
            label = pg.TextItem(name, color=ink)
            label.textItem.document().setDocumentMargin(0)
            label.updateTextPos()
            self.p.addItem(label, ignoreBounds=True)
            self.items.append((float(x), float(y), label))
        self.arrange()

    def arrange(self, *_):
        view = self.p.getViewBox()
        (x0, x1), (y0, y1) = view.viewRange()
        if not self.items or x1 <= x0 or y1 <= y0:
            return
        sx, sy = view.width() / (x1 - x0), view.height() / (y1 - y0)
        if not sx > 0 or not sy > 0:
            return
        frame = QRectF(0, 0, view.width(), view.height())
        spots = [((x - x0) * sx, (y1 - y) * sy) for x, y, _ in self.items]
        dots_ = [QRectF(px - 7, py - 7, 14, 14) for px, py in spots]
        sizes = [label.textItem.boundingRect() for _, _, label in self.items]
        area = lambda r: max(r.width(), 0) * max(r.height(), 0)
        boxes, places = [None] * len(spots), [self.PLACES[0]] * len(spots)
        for _ in range(4):
            for i, ((px, py), size_) in enumerate(zip(spots, sizes)):
                best = None
                for n, (ax, ay, dx, dy) in enumerate(self.PLACES):
                    dx, dy = dx + 3 * np.sign(dx), dy + 3 * np.sign(dy)
                    box = QRectF(px + dx - ax * size_.width(), py + dy - ay * size_.height(),
                                 size_.width(), size_.height())
                    cost = n + 9 * (area(box) - area(box.intersected(frame))) + sum(
                        area(box.intersected(o)) for j, o in enumerate(boxes)
                        if o is not None and j != i) + sum(
                        area(box.intersected(o)) for o in dots_)
                    if best is None or cost < best[0]:
                        best = cost, box, (ax, ay, dx, dy)
                boxes[i], places[i] = best[1:]
        seen = []
        for i, ((x, y, label), (ax, ay, dx, dy)) in enumerate(zip(self.items, places)):
            # sin sitio, mejor sin nombre que ilegible: se ve al pasar el ratón
            clear = sum(area(boxes[i].intersected(b)) for b in seen) <= .05 * area(boxes[i])
            label.setVisible(clear)
            if clear:
                seen.append(boxes[i])
            label.setAnchor((ax, ay))
            label.setPos(x + dx / sx, y - dy / sy)


# -- textos ---------------------------------------------------------------------------

NOTE_WIDTH = 270         # lo más ancho que pide una nota: el panel izquierdo no crece después


class Note(QLabel):
    """Texto con formato que ocupa lo que necesita y deja abrir sus enlaces."""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setOpenExternalLinks(True)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)

    def changeEvent(self, event):
        """Los enlaces guardan el color del tema con el que se escribieron."""
        super().changeEvent(event)
        if event.type() == event.Type.PaletteChange and self.text():
            text_ = self.text()
            self.setText("")
            self.setText(text_)

    def sizeHint(self):
        size = super().sizeHint()
        if size.width() > NOTE_WIDTH:
            size = QSize(NOTE_WIDTH, self.heightForWidth(NOTE_WIDTH))
        return size


class NoteArea(QScrollArea):
    """Una ``Note`` debajo de un dibujo: pide lo que ocupa y, si no hay sitio, se desplaza."""

    def __init__(self, note):
        super().__init__()
        self.note = note
        note.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.setWidget(note)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.viewport().setAutoFillBackground(False)
        note.setAutoFillBackground(False)
        note.installEventFilter(self)

    def _height(self):
        return max(self.note.heightForWidth(max(self.width(), 100)), 0) if self.note.text() else 0

    def sizeHint(self):
        return QSize(NOTE_WIDTH, self._height())

    def minimumSizeHint(self):
        return QSize(100, min(self._height(), 4 * self.fontMetrics().lineSpacing()))

    def eventFilter(self, source, event):
        if event.type() == event.Type.LayoutRequest or event.type() == event.Type.UpdateRequest:
            self.updateGeometry()
        return super().eventFilter(source, event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.updateGeometry()


class SideArea(QScrollArea):
    """Una ``Note`` con una tabla ancha: se desplaza de lado y, de alto, ocupa lo que necesita."""

    def __init__(self, note):
        super().__init__()
        self.note = note
        self.setWidget(note)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        for w in (self.viewport(), note):
            w.setAutoFillBackground(False)

    def heightForWidth(self, width):
        if not self.note.text():
            return 0
        least = self.note.minimumWidth()
        bar = self.horizontalScrollBar().sizeHint().height() if least > width else 0
        return self.note.heightForWidth(max(width, least)) + bar

    def sizeHint(self):
        return QSize(NOTE_WIDTH, self.heightForWidth(max(self.width(), 100)))

    def minimumSizeHint(self):
        return QSize(100, 0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self.updateGeometry()


# -- ajustes guardados ----------------------------------------------------------------

def one_of(values):
    values = list(values)

    def check(v):
        if v not in values:
            raise ValueError(v)
        return v
    return check


def number(low=None, high=None, kind=float):
    """Número finito recortado a ``[low, high]``."""
    def check(v):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real) \
                or not math.isfinite(v):
            raise ValueError(v)
        v = kind(v)
        v = v if low is None else max(kind(low), v)
        return v if high is None else min(kind(high), v)
    return check


def boolean(v):
    if isinstance(v, (bool, np.bool_)) or (isinstance(v, numbers.Integral) and v in (0, 1)):
        return bool(v)
    raise ValueError(v)


def text(v):
    if not isinstance(v, str):
        raise ValueError(v)
    return v


def text_list(v):
    if not isinstance(v, (list, tuple)):
        raise ValueError(v)
    return [x for x in v if isinstance(x, str)]


def sanitize_settings(widget, rules):
    """Un ajuste guardado que ya no vale vuelve a su valor por defecto, sin romper el widget."""
    settings = type(widget).settingsHandler.provider.settings
    for name, check in rules.items():
        try:
            setattr(widget, name, check(getattr(widget, name)))
        except (ValueError, TypeError, OverflowError):
            setattr(widget, name, copy.deepcopy(settings[name].default))
