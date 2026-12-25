# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""El diagrama de un diseño: un recuadro por bloque, de la entrada a la salida, que se cambia ahí
mismo."""
from AnyQt.QtCore import QPoint, QPointF, QRect, QRectF, QSignalBlocker, QSize, Qt, Signal
from AnyQt.QtGui import QColor, QPainter, QPalette, QPen, QPolygonF
from AnyQt.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ..i18n import tr
from ._common import BLUE, GREEN, GREY, Note, esc, num, percent

SHEETS, SHIFT = 4, 4              # hojas que asoman, como mucho, detrás de un bloque que se repite
ARROW = 20


def _filled(block, design):
    """``(nombre, qué hace)`` de un bloque, con sus números puestos."""
    name, does = tr(block.name), tr(block.does)
    if block.key.startswith("stage"):
        name = tr(block.name).format(block.key[5:])
    if "{}" in does:
        width = design.values["width"] * (8 if design.kind == "convolution" else 1)
        does = does.format(num(width, 0))
    return name, does


class Fields(QWidget):
    """Los números de un bloque, uno al lado de otro; el que no cabe pasa a la línea siguiente."""
    GAP = 14, 4

    def __init__(self):
        super().__init__()
        self.pairs = []
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def add(self, label, combo):
        pair = QWidget(self)
        lay = QHBoxLayout(pair)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(label)
        lay.addWidget(combo)
        self.pairs.append(pair)

    def _places(self, width):
        """``(sitio de cada uno, alto)``."""
        x = y = tall = 0
        out = []
        for pair in self.pairs:
            size = pair.sizeHint()
            if x and x + size.width() > width:
                x, y = 0, y + tall + self.GAP[1]
                tall = 0
            out.append(QRect(QPoint(x, y), size))
            x, tall = x + size.width() + self.GAP[0], max(tall, size.height())
        return out, y + tall

    def heightForWidth(self, width):
        return self._places(width)[1]

    def sizeHint(self):
        wide = sum(p.sizeHint().width() + self.GAP[0] for p in self.pairs) - self.GAP[0]
        return QSize(wide, self.heightForWidth(wide))

    def minimumSizeHint(self):
        return QSize(max(p.sizeHint().width() for p in self.pairs),
                     max(p.sizeHint().height() for p in self.pairs))

    def _place(self):
        for pair, place in zip(self.pairs, self._places(self.width())[0]):
            pair.setGeometry(place)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place()

    def event(self, event):
        if event.type() == event.Type.LayoutRequest:     # otro idioma, otra letra
            self.updateGeometry()
            self._place()
        return super().event(event)


class Card(QWidget):
    """Un bloque: su nombre, qué hace, cuánto pesa y los números que se pueden cambiar."""
    changed = Signal(str, int)

    def __init__(self, block, color):
        super().__init__()
        self.color, self.share, self.repeats = QColor(color), None, 1
        self.title, self.weight, self.does = QLabel(), QLabel(), Note()
        self.title.setTextFormat(Qt.TextFormat.RichText)
        self.weight.setTextFormat(Qt.TextFormat.RichText)
        self.fields = {}
        head = QHBoxLayout()
        head.addWidget(self.title, 1)
        head.addWidget(self.weight)
        lay = QVBoxLayout(self)
        edge = 10 + SHEETS * SHIFT
        lay.setContentsMargins(16, 7, edge, 11 + SHEETS * SHIFT)
        lay.setSpacing(3)
        lay.addLayout(head)
        lay.addWidget(self.does)
        if block.fields:
            row = Fields()
            for f in block.fields:
                label, combo = QLabel(), QComboBox()
                for v in f.choices:
                    combo.addItem(("%d %s" % (v, f.unit)).strip(), v)
                combo.activated.connect(lambda i, key=f.key, combo=combo: self.changed.emit(
                    key, combo.itemData(i)))
                label.setBuddy(combo)
                self.fields[f.key] = label, combo, f
                row.add(label, combo)
            lay.addWidget(row)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)

    def fill(self, block, design, total, values):
        name, does = _filled(block, design)
        self.repeats = block.repeats
        self.title.setText("<b>%s</b>%s" % (esc(name), " × %d" % block.repeats
                                            if block.repeats > 1 else ""))
        self.does.setText("<span style='color:%s'>%s</span>" % (GREY, esc(does)))
        self.share = block.parameters / total if total else None
        weight = ""
        if total:
            part = percent(max(self.share, .001), 0 if self.share >= .1 else 1)
            weight = tr("nothing to learn") if not block.parameters else "%s · %s%s" % (
                num(block.parameters, 0), "< " if self.share < .001 else "", part)
        self.weight.setText("<span style='color:%s'>%s</span>" % (GREY, esc(weight)))
        for key, (label, combo, f) in self.fields.items():
            label.setText(tr(f.name) + ":")
            with QSignalBlocker(combo):
                combo.setCurrentIndex(combo.findData(values[key]))
            combo.setAccessibleName("%s, %s" % (name, tr(f.name)))
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        base = self.palette().color(QPalette.ColorRole.Base)
        line = QColor(self.palette().color(QPalette.ColorRole.Text))
        line.setAlpha(60)
        body = QRectF(self.rect()).adjusted(1, 1, -SHEETS * SHIFT - 1, -SHEETS * SHIFT - 1)
        p.setPen(QPen(line, 1))
        p.setBrush(base)
        for i in range(min(self.repeats - 1, SHEETS), -1, -1):
            p.drawRoundedRect(body.translated(i * SHIFT, i * SHIFT), 6, 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.color)
        p.drawRoundedRect(QRectF(body.x() + 4, body.y() + 7, 4, body.height() - 14), 2, 2)
        if self.share:                              # cuánto del modelo es
            rail = QRectF(body.x() + 15, body.bottom() - 7, body.width() - 26, 3)
            soft = QColor(line)
            soft.setAlpha(28)
            p.setBrush(soft)
            p.drawRoundedRect(rail, 1.5, 1.5)
            p.setBrush(self.color)
            p.drawRoundedRect(QRectF(rail.x(), rail.y(), max(rail.width() * self.share, 3),
                                     rail.height()), 1.5, 1.5)
        p.end()


class Arrow(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(ARROW)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(GREY), 2))
        x, low = self.width() / 2, self.height() - 3
        p.drawLine(QPointF(x, 0), QPointF(x, low - 5))
        p.setBrush(QColor(GREY))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(QPolygonF([QPointF(x - 5, low - 6), QPointF(x + 5, low - 6), QPointF(x, low)]))
        p.end()


class Diagram(QWidget):
    """``changed(número, valor)``: se ha elegido otro en un bloque."""
    changed = Signal(str, int)

    def __init__(self):
        super().__init__()
        self.shape, self.cards = None, []
        self.column = QVBoxLayout(self)
        self.column.setContentsMargins(4, 4, 4, 4)
        self.column.setSpacing(0)

    def show_design(self, design):
        blocks = design.blocks()
        shape = design.kind, design.mode, tuple(b.key for b in blocks)
        if shape != self.shape:                     # si solo cambian números, no se rehace nada
            self.shape = shape
            self._build(design, blocks)
        total = sum(b.parameters for b in blocks)
        values = {"rank": design.rank, **design.values}
        for card, block in zip(self.cards, blocks):
            card.fill(block, design, total, values)

    def _build(self, design, blocks):
        while self.column.count():
            w = self.column.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        self.cards = []
        for i, b in enumerate(blocks):
            if i:
                self.column.addWidget(Arrow())
            quiet = b.key == "base" or not b.parameters and design.base is None
            card = Card(b, GREY if quiet else GREEN if design.base is not None else BLUE)
            card.changed.connect(self.changed)
            self.cards.append(card)
            self.column.addWidget(card)
        self.column.addStretch(1)
