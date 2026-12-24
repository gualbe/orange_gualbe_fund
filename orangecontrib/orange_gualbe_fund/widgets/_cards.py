# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Fichas de modelos que se eligen de un vistazo.

El color dice siempre lo mismo que en el mapa: la licencia. El tipo de datos se dice con la forma.
"""
from AnyQt.QtCore import (QAbstractListModel, QItemSelectionModel, QModelIndex, QPointF, QRectF,
                          QSize, Qt, Signal)
from AnyQt.QtGui import QColor, QPainter, QPalette, QPen, QPolygonF
from AnyQt.QtWidgets import QAbstractItemView, QListView, QStyle, QStyledItemDelegate

from .. import api
from ..i18n import msg_text, tr
from ._common import GREEN, GREY, esc, parameters, size
from ._shared import DATA_LABELS, FREE, LIMITED, TASK_LABELS

CARD = QSize(224, 92)
ROLE = Qt.ItemDataRole.UserRole + 1


def draw_kind(p, kind, area, color):
    """Un cuadrado para tablas, un triángulo para series y un círculo para imágenes."""
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    if kind == api.TABLE:
        p.drawRoundedRect(area, 2, 2)
    elif kind == api.SERIES:
        p.drawPolygon(QPolygonF([QPointF(area.center().x(), area.top()), area.bottomRight(),
                                 area.bottomLeft()]))
    else:
        p.drawEllipse(area)


class Card:
    """Lo que enseña una ficha. ``fits``: ``None``, sin datos; si no, ``(bool, motivo)``."""

    def __init__(self, entry, here=False, fits=None):
        self.entry, self.here, self.fits = entry, here, fits

    @property
    def key(self):
        return self.entry.key


class CardModel(QAbstractListModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cards = []

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.cards)

    def set_cards(self, cards):
        self.beginResetModel()
        self.cards = list(cards)
        self.endResetModel()

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not 0 <= index.row() < len(self.cards):
            return None
        c = self.cards[index.row()]
        if role == ROLE:
            return c
        if role == Qt.ItemDataRole.DisplayRole:
            return c.entry.name
        if role == Qt.ItemDataRole.ToolTipRole:
            lines = ["<b>%s</b>" % esc(c.entry.name), esc(tr(DATA_LABELS[c.entry.data])),
                     esc(c.entry.licence.name)]
            if c.here:
                lines.append(tr("Already on this computer"))
            if c.fits is not None:
                lines.append(tr("It can be used with your data") if c.fits[0]
                             else esc(msg_text(c.fits[1])))
            return "<br>".join(lines)
        return None


class CardDelegate(QStyledItemDelegate):
    size = CARD

    def sizeHint(self, option, index):
        return self.size

    def paint(self, p, option, index):
        c = index.data(ROLE)
        if c is None:
            return
        e, pal = c.entry, option.palette
        chosen = bool(option.state & QStyle.StateFlag.State_Selected)
        ink, base = pal.color(QPalette.ColorRole.Text), pal.color(QPalette.ColorRole.Base)
        faded = c.fits is not None and not c.fits[0]
        color = QColor(LIMITED if e.licence.restricted else FREE)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(option.rect).adjusted(4, 4, -4, -4)
        edge = QColor(ink)
        edge.setAlpha(50)
        p.setBrush(base)
        p.setPen(QPen(pal.color(QPalette.ColorRole.Highlight), 2.5) if chosen else QPen(edge, 1))
        p.drawRoundedRect(area, 6, 6)
        if faded:
            p.setOpacity(.45)
        inner = area.adjusted(10, 7, -10, -7)
        line = option.fontMetrics.height() + 2
        draw_kind(p, e.data, QRectF(inner.x(), inner.y() + 3, 11, 11), color)
        font = option.font
        font.setBold(True)
        p.setFont(font)
        p.setPen(ink)
        left, center = Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignVCenter
        room = inner.width() - 18 - (18 if c.here else 0)
        p.drawText(QRectF(inner.x() + 18, inner.y(), room, line), int(left | center),
                   p.fontMetrics().elidedText(e.name, Qt.TextElideMode.ElideRight, int(room)))
        if c.here:
            p.setPen(QColor(GREEN))
            p.drawText(QRectF(inner.right() - 16, inner.y(), 16, line),
                       int(Qt.AlignmentFlag.AlignRight | center), "✓")
        font.setBold(False)
        p.setFont(font)
        soft = QColor(ink)
        soft.setAlpha(165)
        p.setPen(soft)
        tasks = " · ".join(tr(TASK_LABELS[t]) for t in e.tasks)
        cut = lambda t, w: p.fontMetrics().elidedText(t, Qt.TextElideMode.ElideRight, int(w))
        p.drawText(QRectF(inner.x(), inner.y() + line, inner.width(), line), int(left | center),
                   cut(tasks, inner.width()))
        numbers = size(e.size) + (" · " + tr("{} parameters").format(parameters(e.parameters))
                                  if e.parameters else "")
        p.drawText(QRectF(inner.x(), inner.y() + 2 * line, inner.width(), line),
                   int(left | center), cut(numbers, inner.width()))
        text = tr("Research only" if e.licence.restricted else "Free to use")
        foot = QRectF(inner.x(), inner.y() + 3 * line, inner.width(), line)
        p.setPen(color if not faded else QColor(GREY))
        p.drawText(foot, int(left | center), text)
        if c.fits is not None and c.fits[0]:
            p.setPen(ink)
            p.drawText(foot, int(Qt.AlignmentFlag.AlignRight | center), tr("your data ✓"))
        p.restore()


class CardList(QListView):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.cards = CardModel(self)
        self.setModel(self.cards)
        self.setItemDelegate(CardDelegate(self))
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setUniformItemSizes(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setSpacing(0)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self._quiet = False
        self.selectionModel().selectionChanged.connect(
            lambda *_: None if self._quiet else self.changed.emit())

    def resizeEvent(self, event):
        """Las fichas se ensanchan hasta llenar la fila."""
        wide = self.viewport().width() - 2
        size_ = QSize(max(wide // max(wide // CARD.width(), 1), CARD.width()), CARD.height())
        if size_ != self.itemDelegate().size:
            self.itemDelegate().size = size_
            self.scheduleDelayedItemsLayout()
        super().resizeEvent(event)

    def set_cards(self, cards, chosen=""):
        self._quiet = True
        at = self.verticalScrollBar().value()
        self.cards.set_cards(cards)
        self.verticalScrollBar().setValue(at)
        self.choose(chosen)
        self._quiet = False

    def choose(self, key):
        before, self._quiet = self._quiet, True
        for i, c in enumerate(self.cards.cards):
            if c.key == key:
                index = self.cards.index(i)
                self.selectionModel().setCurrentIndex(
                    index, QItemSelectionModel.SelectionFlag.ClearAndSelect)
                self.scrollTo(index)
                break
        else:
            self.selectionModel().clear()
        self._quiet = before

    @property
    def chosen(self):
        rows = self.selectionModel().selectedIndexes()
        return self.cards.cards[rows[0].row()].key if rows else ""
