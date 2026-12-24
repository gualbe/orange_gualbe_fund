# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""La radiografía de un modelo: sus bloques y lo que pesa cada uno."""
from AnyQt.QtCore import QRectF, QSize, Qt
from AnyQt.QtGui import QColor, QPainter, QPalette
from AnyQt.QtWidgets import QSizePolicy, QToolTip, QWidget

from ..i18n import tr
from ._common import BLUE, GREY, esc, num, parameters, percent, size

MOST = 12                       # bloques que se enseñan; los pequeños se juntan


def rows(anatomy):
    """``[(nombre, repeticiones, parámetros, bloque o None)]`` en el orden del fichero."""
    blocks = anatomy.blocks()
    if len(blocks) <= MOST:
        return [(b.name, b.repeats, b.parameters, b) for b in blocks]
    big = {id(b) for b in sorted(blocks, key=lambda b: -b.parameters)[:MOST - 1]}
    out = [(b.name, b.repeats, b.parameters, b) for b in blocks if id(b) in big]
    rest = [b for b in blocks if id(b) not in big]
    out.append((None, len(rest), sum(b.parameters for b in rest), None))
    return out


class AnatomyView(QWidget):
    """Una barra por bloque, partida en tantos trozos como capas repite."""

    def __init__(self):
        super().__init__()
        self.parts = []                         # (título, Anatomy, filas)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_anatomy(self, found):
        """``{fichero: Anatomy}``, o ``None``."""
        found = found or {}
        self.parts = [(name if len(found) > 1 else "", a, rows(a)) for name, a in found.items()]
        self.setVisible(bool(self.parts))
        self.updateGeometry()
        self.update()

    @property
    def _line(self):
        return self.fontMetrics().height() + 4

    def sizeHint(self):
        n = sum(2 * len(r) + 1.4 + bool(t) for t, _, r in self.parts)
        return QSize(240, int(self._line * n) + 4)

    minimumSizeHint = sizeHint

    def _layout(self):
        """``[(rectángulo, fila, parámetros del modelo)]`` y los títulos con su altura."""
        y, bars, titles = 0., [], []
        for title, anatomy, found in self.parts:
            head = tr("{} parameters · {} · {}").format(
                parameters(anatomy.parameters), size(anatomy.bytes),
                ", ".join(sorted(anatomy.dtypes, key=lambda k: -anatomy.dtypes[k])[:2]))
            if title:
                titles.append((y, title, True))
                y += self._line
            titles.append((y, head, False))
            y += self._line * 1.4
            for row in found:
                bars.append((QRectF(0, y, self.width(), 2 * self._line), row, anatomy.parameters))
                y += 2 * self._line
        return bars, titles

    @staticmethod
    def _name(row):
        name, repeats, n, block = row
        if block is None:
            return tr("{} smaller blocks").format(repeats)
        if name.endswith(".*"):
            return "%s × %d" % (name[:-2], repeats)
        return name

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = self.palette().color(QPalette.ColorRole.Text)
        soft = QColor(ink)
        soft.setAlpha(24)
        bars, titles = self._layout()
        for y, text, strong in titles:
            font = self.font()
            font.setBold(strong)
            p.setFont(font)
            p.setPen(ink if strong else QColor(GREY))
            p.drawText(QRectF(0, y, self.width(), self._line), int(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), text)
        p.setFont(self.font())
        line = self._line
        for area, row, total in bars:
            _, repeats, n, block = row
            share = n / total if total else 0
            right = "%s · %s" % (parameters(n), percent(share, 0 if share >= .1 else 1))
            wide = p.fontMetrics().horizontalAdvance(right)
            p.setPen(ink)
            p.drawText(QRectF(0, area.y(), area.width() - wide - 10, line), int(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                p.fontMetrics().elidedText(self._name(row), Qt.TextElideMode.ElideMiddle,
                                           int(area.width() - wide - 10)))
            p.setPen(QColor(GREY))
            p.drawText(QRectF(0, area.y(), area.width(), line), int(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), right)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(soft)
            rail = QRectF(0, area.y() + line, area.width(), line - 9)
            p.drawRoundedRect(rail, 2, 2)
            pieces = repeats if block is not None and row[0].endswith(".*") else 1
            full = max(rail.width() * share, 2)
            gap = 1.5 if full / pieces > 4 else 0
            p.setBrush(QColor(BLUE if block is not None else GREY))
            for i in range(pieces if gap else 1):
                w = full / (pieces if gap else 1)
                p.drawRect(QRectF(i * w, rail.y(), max(w - gap, 1), rail.height()))
        p.end()

    def event(self, event):
        if event.type() == event.Type.ToolTip:
            for area, row, _ in self._layout()[0]:
                if area.contains(QRectF(event.pos().x(), event.pos().y(), 1, 1)):
                    QToolTip.showText(event.globalPos(), self._tip(row), self)
                    return True
            QToolTip.hideText()
            return True
        return super().event(event)

    def _tip(self, row):
        block = row[3]
        if block is None:
            return self._name(row)
        lines = ["<b>%s</b>" % esc(self._name(row))]
        lines += ["%s: %s" % (esc(t.name), " × ".join(num(d, 0) for d in t.shape) or "1")
                  for t in block.tensors[:14]]
        if len(block.tensors) > 14:
            lines.append(tr("and {} more").format(len(block.tensors) - 14))
        return "<br>".join(lines)
