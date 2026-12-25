# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Model Designer: dibujar un modelo propio, o decidir cómo se ajusta uno descargado."""
from AnyQt.QtCore import QSignalBlocker, QSize, Qt
from AnyQt.QtWidgets import (QButtonGroup, QComboBox, QFormLayout, QLabel, QLineEdit, QRadioButton,
                             QScrollArea)

from Orange.data import Table
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Output

from .. import api, fitting, trial
from ..core import design as designs, recipe as recipes, setup as machine, trainer
from ..i18n import msg_text, tr
from ..runtime import models
from ._base import FundWidget
from ._blocks import Diagram
from ._common import (GREY, ORANGE, RED, Note, NoteArea, esc, num, one_of, sanitize_settings,
                      seconds, short, size, text)
from ._model import ModelBox
from ._shared import DATA_LABELS, TASK_LABELS, bus
from ._trainingview import MODE_LABELS

TUNE = "tune"
FIRST = {api.SERIES: "chronos-2-small"}            # Chronos-3 no se puede ajustar
SIZE_LABELS = {"mini": "Mini", "small": "Small", "medium": "Medium"}
ABOUT = {
    "table": "It learns to read whole tables, like TabICL: at the end it predicts yours without "
             "training again.",
    "series": "It learns to go on with a series from its past, like Chronos.",
    "convolution": "It looks for shapes in the images, from small to large. The one that needs the "
                   "fewest images.",
    "transformer": "It cuts the images into pieces and compares them. It needs more images than the "
                   "convolutional one.",
    TUNE: "It starts from what a downloaded model already knows. With few data, this is what works "
          "best."}


class OWModelDesigner(FundWidget):
    name = "Model Designer"
    description = "Design a model of your own, or how to adjust a pretrained one, for Model Trainer."
    icon = "icons/modeldesigner.svg"
    priority = 40
    keywords = ["foundation", "architecture", "design", "transformer", "lora", "layers", "diseñar",
                "arquitectura", "capas"]

    class Inputs:
        model = Input("Foundation Model", api.ModelRef)
        data = Input("Data", Table)

    class Outputs:
        design = Output("Model Design", api.Design)

    saved_model = Setting(None)                     # referencia, sin rutas ni pesos
    saved = Setting({})                             # {arquitectura: diseño}, para volver a cada uno
    what = Setting("")                              # arquitectura, o TUNE; vacío: la de los datos
    tune_mode = Setting(api.LORA)
    rank = Setting(8)
    model_name = Setting("", schema_only=True)

    def __init__(self):
        super().__init__()
        sanitize_settings(self, {
            "saved": _designs, "what": one_of(("", TUNE) + tuple(api.KINDS)),
            "tune_mode": one_of((api.LORA, api.LAST)), "rank": one_of(designs.RANKS),
            "model_name": text})
        self.data = self.given = self.sent = None
        self.trouble = []                           # lo que no cuadra

        box = self.tbox(self.controlArea, "Template")
        self.kind_combo = QComboBox()
        self.kind_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.kind_combo.setMinimumContentsLength(14)
        self.kind_combo.activated.connect(lambda i: self._pick(self.kind_combo.itemData(i)))
        self.kind_note = Note()
        for w in (self.kind_combo, self.kind_note):
            box.layout().addWidget(w)
        self.form = QFormLayout()
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        box.layout().addLayout(self.form)
        self.task_combo, self.task_label = QComboBox(), QLabel()
        self.task_combo.activated.connect(lambda i: self._set_task(self.task_combo.itemData(i)))
        self.name_edit, label = QLineEdit(self.model_name), QLabel()
        self.name_edit.setMaxLength(180)
        self.name_edit.editingFinished.connect(self._renamed)
        self.bind(self.task_label.setText, "Task:")
        self.bind(label.setText, "Name:")
        self.form.addRow(self.task_label, self.task_combo)
        self.form.addRow(label, self.name_edit)

        self.size_box = self.tbox(self.controlArea, "Size")
        self.size_group, self.size_buttons = QButtonGroup(self), {}
        for s in api.SIZES:
            b = self.size_buttons[s] = QRadioButton()
            self.size_group.addButton(b)
            b.clicked.connect(lambda _, s=s: self._set_size(s))
            self.size_box.layout().addWidget(b)
        self.custom_note = Note()
        self.size_box.layout().addWidget(self.custom_note)

        self.model_part = self.tbox(self.controlArea, "Model to adjust")
        self.model_box = ModelBox([api.TABLE, api.IMAGE, api.SERIES], self.saved_model,
                                  lambda ref: api.cannot_tune(models(), ref) is None, FIRST)
        self.model_box.changed.connect(self._other_model)
        self.model_part.layout().addWidget(self.model_box)
        self.mode_buttons = self.tradios(self.model_part, "tune_mode", [
            (m, MODE_LABELS[m]) for m in (api.LORA, api.LAST)], self.refresh)
        gui.rubber(self.controlArea)

        self.trouble_note, self.numbers_note = Note(), Note()
        self.mainArea.layout().addWidget(self.trouble_note)
        self.diagram, scroll = Diagram(), QScrollArea()
        self.diagram.changed.connect(self._changed)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self.diagram)
        for w in (scroll.viewport(), self.diagram):
            w.setAutoFillBackground(False)
        self.mainArea.layout().addWidget(scroll, 1)
        self.numbers_area = NoteArea(self.numbers_note)
        self.mainArea.layout().addWidget(self.numbers_area)
        bus.changed.connect(self.refresh)
        self.i18n_init("modeldesigner")
        self.handleNewSignals()

    def sizeHint(self):
        return QSize(860, 760)

    # - entradas -
    @Inputs.model
    def set_model(self, ref):
        self.given = ref

    @Inputs.data
    def set_data(self, data):
        self.data = data

    def handleNewSignals(self):
        self.model_box.blockSignals(True)
        if self.data is not None:
            likely = trial.kind_of(self.data)
            self.model_box.set_kind(likely, [likely] + [
                k for k in (api.TABLE, api.IMAGE, api.SERIES) if k != likely])
        self.model_box.connect_model(self.given)
        self.model_box.blockSignals(False)
        self.refresh()

    # - lo elegido -
    @property
    def kind(self):
        """La arquitectura que se dibuja, o ``TUNE``."""
        if self.given is not None:
            return TUNE                             # un modelo conectado es para ajustarlo
        if self.what:
            return self.what
        likely = trial.kind_of(self.data) if self.data is not None else api.TABLE
        return next(k.key for k in api.KINDS.values() if k.data == likely)

    def design(self):
        name, kind = self.model_name, self.kind
        if kind == TUNE:
            ref = self.model_box.ref
            return api.Design.tune(ref, self.tune_mode, self.rank, name or "%s %s" % (
                ref.name[:180], tr("(adjusted)")))
        d = self.saved.get(kind)
        d = api.Design.from_dict(d) if d is not None else api.Design.new(kind, task=self._task())
        return designs.replace(d, name=name or tr("My model"))

    def _task(self):
        """Tablas: la del objetivo de los datos, si se sabe."""
        cv = self.data.domain.class_var if self.data is not None else None
        return api.REGRESSION if cv is not None and cv.is_continuous else api.CLASSIFICATION

    def _pick(self, kind):
        self.what = kind
        self.refresh()

    def _keep(self, d):
        self.what = d.kind
        self.saved = {**self.saved, d.kind: d.to_dict()}
        self.refresh()

    def _set_task(self, task):
        self._keep(designs.replace(self.design(), task=task))

    def _set_size(self, name):
        d = self.design()
        self._keep(designs.replace(d, values=dict(api.KINDS[d.kind].sizes[name])))

    def _changed(self, key, value):
        """Se ha elegido un número en un bloque."""
        if key == "rank":
            self.rank = value
            self.refresh()
        else:
            self._keep(self.design().change(**{key: value}))

    def _renamed(self):
        if self.name_edit.text().strip() != self.model_name:
            self.model_name = self.name_edit.text().strip()
            self.refresh()

    def _other_model(self):
        self.saved_model = self.model_box.saved
        self.refresh()

    # - enseñar y enviar -
    def refresh(self):
        d = self.design()
        self.trouble = list(d.problems())
        if d.base is not None:
            self.trouble += [m for m in (api.cannot_tune(models(), d.base),) if m is not None]
        if self.data is not None and not self.trouble:
            self.trouble += [m for m in (fitting.mismatch(d, self.data),) if m is not None]
        self._show_controls(d)
        self.diagram.show_design(d)
        self._show_numbers(d)
        self.trouble_note.setText("<br>".join("<b><span style='color:%s'>%s</span></b>" % (
            RED, esc(msg_text(m))) for m in self.trouble))
        self.trouble_note.setVisible(bool(self.trouble))
        # con otros datos, el diseño sigue valiendo: solo se deja de enviar si no se puede entrenar
        good = d if not d.problems() and (d.base is None or not self.trouble) else None
        if good != self.sent or good is None:
            self.sent = good
            self.Outputs.design.send(good)

    def _show_controls(self, d):
        kind, tune = self.kind, d.base is not None
        with QSignalBlocker(self.kind_combo):
            self.kind_combo.clear()
            for k in api.KINDS.values():
                self.kind_combo.addItem("%s · %s" % (tr(DATA_LABELS[k.data]), tr(k.name)), k.key)
            self.kind_combo.addItem(tr("Adjust a downloaded model"), TUNE)
            self.kind_combo.setCurrentIndex(self.kind_combo.findData(kind))
        self.kind_combo.setEnabled(self.given is None)
        self.kind_note.setText(esc(tr(ABOUT[kind])))
        table = not tune and d.data == api.TABLE
        with QSignalBlocker(self.task_combo):
            self.task_combo.clear()
            for t in (api.CLASSIFICATION, api.REGRESSION):
                self.task_combo.addItem(tr(TASK_LABELS[t]), t)
            self.task_combo.setCurrentIndex(max(self.task_combo.findData(d.task), 0))
        for w in (self.task_combo, self.task_label):
            w.setVisible(table)
        self.name_edit.setPlaceholderText(d.name if not self.model_name else "")
        self.size_box.setVisible(not tune)
        self.model_part.setVisible(tune)
        if tune:
            return
        self.size_group.setExclusive(False)         # con los números cambiados, ninguno
        for s, b in self.size_buttons.items():
            n = api.Design.new(d.kind, s, d.task).parameters
            b.setText("%s (%s)" % (tr(SIZE_LABELS[s]), tr("{} parameters").format(short(n, 2))))
            b.setChecked(s == d.size)
        self.size_group.setExclusive(True)
        self.custom_note.setText("" if d.size else esc(tr("With numbers of your own")))
        self.custom_note.setVisible(not d.size)

    def estimate(self, d):
        """``(receta, parámetros, memoria, segundos, si es según este equipo)``."""
        if self.data is not None and fitting.mismatch(d, self.data) is None:
            shape = fitting.shape(d, self.data)
        else:
            shape = EXAMPLE
        recipe = recipes.with_columns(d, fitting.usual(d, shape), shape.columns)
        total = trainer.parameters(models(), d)
        spent = recipes.seconds(d, recipe, total, recipe["steps"])
        pace = trainer.pace(models(), d.data)
        return recipe, total, recipes.memory(d, recipe, total), spent * (pace or 1), pace is not None

    def _show_numbers(self, d):
        recipe, total, memory, spent, mine = self.estimate(d)
        rows = [(tr("Parameters"), num(total, 0) if d.base is None else tr(
                    "{}, of which only a few learn").format(short(total, 2))),
                (tr("Size on disk"), size(d.bytes) if d.base is None else tr(
                    "only the changes are saved")),
                (tr("Memory to train it"), tr("up to {}").format(size(memory))),
                (tr("Time to train it"), tr("about {}, with {} steps").format(
                    seconds(_round(spent)), num(recipe["steps"], 0)))]
        out = "<table cellspacing='0' cellpadding='2'>%s</table>" % "".join(
            "<tr><td><span style='color:%s'>%s</span>&nbsp;&nbsp;</td><td><b>%s</b></td></tr>" % (
                GREY, esc(k), esc(v)) for k, v in rows)
        notes = [tr("The time is estimated from what this computer took before.") if mine else tr(
            "The time was measured on an Apple M4 Max with its graphics card: other computers may "
            "take several times longer. Model Trainer gives the real one after a few steps.")]
        real = self.data is not None and fitting.mismatch(d, self.data) is None
        if not real and (d.data != api.TABLE or d.base is not None):
            notes.insert(0, tr("Without data, it is estimated with an example: 1,000 rows or images, "
                               "or a series of 1,000 steps."))
        limit = machine.total_memory()
        found = recipes.fits(d, recipe, total, limit)
        warn = ["<span style='color:%s'>%s</span>" % (ORANGE, esc(msg_text(found)))] if found else []
        if d.base is None:
            notes.insert(0, tr("It will not match the downloaded models, which learnt from millions "
                               "of examples."))
        self.numbers_note.setText("<br>".join([out] + warn + [
            "<span style='color:%s'>%s</span>" % (GREY, esc(" ".join(notes)))]))
        self.numbers_area.updateGeometry()

    def retranslate_dynamic(self):
        self.model_box.retranslate()
        self.refresh()

    def onDeleteWidget(self):
        bus.changed.disconnect(self.refresh)
        self.model_box.shutdown()
        super().onDeleteWidget()

    def send_report(self):
        d = self.design()
        items = [(tr("Name"), d.name), (tr("Template"), self.kind_combo.currentText())]
        if d.base is not None:
            items += [(tr("Starts from"), d.base.name), (tr("How it is trained"),
                                                         tr(MODE_LABELS[d.mode]))]
        elif d.task:
            items.append((tr("Task"), tr(TASK_LABELS[d.task])))
        self.report_items(items)
        values = {"rank": d.rank, **d.values}
        self.report_items(tr("Blocks"), [
            (c.title.text(), ", ".join("%s %d" % (label.text(), values[key])
                                       for key, (label, _, _) in c.fields.items()) or "–")
            for c in self.diagram.cards])
        self.report_raw(self.numbers_note.text())


EXAMPLE = recipes.Shape(680, 20, 680, 12)          # 1.000 filas o pasos, sin lo que se aparta


def _round(value):
    """Con una sola cifra: es una estimación."""
    return float("%.1g" % value)


def _designs(value):
    """``{arquitectura: diseño}``, sin los que no valgan."""
    if not isinstance(value, dict):
        raise ValueError(value)
    out = {}
    for k, d in value.items():
        try:
            if api.Design.from_dict(d).kind == k and k in api.KINDS:
                out[k] = d
        except (api.ModelError, TypeError):
            pass
    return out


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWModelDesigner).run()
