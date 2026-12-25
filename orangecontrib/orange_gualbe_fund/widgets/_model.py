# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""El recuadro «Model» de los widgets que usan un modelo: el conectado, o uno que se elige."""
from AnyQt.QtCore import QSignalBlocker, Signal
from AnyQt.QtWidgets import QComboBox, QVBoxLayout, QWidget

from .. import api
from ..i18n import tr
from ..runtime import models
from ._common import Note, esc
from ._ready import ReadyBox
from ._shared import bus, licence_line


class ModelBox(QWidget):
    """``ref`` es el modelo que se usa. ``changed``: es otro. ``ready``: ya se puede usar.

    ``saved`` es lo que guarda el flujo: la referencia al elegido aquí, no la del conectado.
    """
    changed = Signal()
    ready_now = Signal()

    def __init__(self, data_kinds, saved=None, wants=None, first=None):
        """``first``: ``{tipo: clave del catálogo}`` del que se propone, si no es el de siempre."""
        super().__init__()
        self.first = first or {}
        self.kinds, self.wants = tuple(data_kinds), wants or (lambda ref: True)
        self.connected = None
        self.chosen = api.ModelRef.from_dict(saved) if isinstance(saved, dict) else None
        self.kind = self.kinds[0]                # el que se propone…
        self.offer = self.kinds                  # …y los que se pueden elegir
        self.replaced = None
        self._settle()
        self.combo, self.note, self.box = QComboBox(), Note(), ReadyBox()
        self.combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(18)
        self.combo.activated.connect(self._picked)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        for w in (self.combo, self.note, self.box):
            lay.addWidget(w)
        self.box.done.connect(self.ready_now)
        bus.changed.connect(self.show_state)
        self.show_state()

    def _settle(self):
        """Un flujo de otro equipo, o de otra versión del add-on: el mismo modelo, si sigue."""
        if self.chosen is None:
            return
        if self.chosen.data not in self.kinds:
            self.chosen = None
            return
        self.kind = self.chosen.data
        m = models()
        if any(e.version_id == self.chosen.version for e in m.catalog):
            return
        try:
            m.store.get(self.chosen.version)
        except api.StoreError:
            for e in m.catalog:                  # el catálogo ya trae otra revisión del modelo
                if e.key == self.chosen.key:
                    self.replaced = self.chosen
                    self.chosen = api.ModelRef.of_entry(e)

    @property
    def ref(self):
        if self.connected or self.chosen:
            return self.connected or self.chosen
        if self.kind in self.first:
            return api.ModelRef.of_entry(models().catalog.get(self.first[self.kind]))
        return api.default(models(), self.kind)

    @property
    def saved(self):
        return self.chosen.to_dict() if self.chosen is not None else None

    @property
    def ready(self):
        return self.box.ready

    def connect_model(self, ref):
        """El que llega por la entrada manda sobre el elegido."""
        before = self.ref
        self.connected = ref
        self._told(before)

    def set_kind(self, kind, offer=None):
        """Lo que piden los datos: el tipo que se propone y los que valen (``offer``). El modelo
        elegido solo se deja si no vale."""
        offer = tuple(offer or (kind,))
        if (kind, offer) == (self.kind, self.offer):
            return
        before, self.kind, self.offer = self.ref, kind, offer
        if self.chosen is not None and self.chosen.data not in offer:
            self.chosen = None
        self._told(before)

    def _picked(self, i):
        before = self.ref
        self.chosen = self.options[i]
        self._told(before)

    def _told(self, before):
        self.show_state()
        if self.ref != before:
            self.changed.emit()

    def show_state(self):
        m, ref = models(), self.ref
        kinds = [self.kind] + [k for k in self.offer if k != self.kind]
        self.options = [r for k in kinds for r in api.available(m, k) if self.wants(r)]
        if ref.version not in {r.version for r in self.options} and self.connected is None:
            self.options.insert(0, ref)
        here = {v["id"] for v in m.store.versions()}
        with QSignalBlocker(self.combo):
            self.combo.clear()
            for r in self.options:
                self.combo.addItem(("✓ " if r.version in here else "    ") + r.name
                                   + (" · " + tr("research only") if r.restricted else ""))
            self.combo.setCurrentIndex(next(
                (i for i, r in enumerate(self.options) if r.version == ref.version), -1))
        self.combo.setVisible(self.connected is None)
        lines = [] if self.connected is None else ["<b>%s</b>" % esc(ref.name)]
        lines.append(licence_line(ref))
        if self.replaced is not None and ref == self.chosen:
            lines.append(esc(tr("The workflow was saved with another revision of this model.")))
        self.note.setText("<br>".join(lines))
        self.box.look(ref)

    def retranslate(self):
        self.show_state()
        self.box.retranslate()

    def shutdown(self):
        try:
            bus.changed.disconnect(self.show_state)
        except (TypeError, RuntimeError):
            pass
        self.box.shutdown()
