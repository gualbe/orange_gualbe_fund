# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Foundation Learner: clasificar o predecir valores con un modelo fundacional."""
import time
from dataclasses import replace

import numpy as np
from AnyQt.QtCore import QRectF, QSize, Qt
from AnyQt.QtGui import QColor, QPainter, QPalette
from AnyQt.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                             QPushButton, QSizePolicy, QStackedWidget, QToolTip, QWidget)

from Orange.base import Learner, Model
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.data.util import get_unique_names
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Output

from .. import api, images, runtime, trial
from ..core.adapters.base import ModelError
from ..i18n import tr
from ..learner import FoundationLearner
from ..runtime import models
from ._base import FundWidget, progress_of
from ._common import (BLUE, GREY, Note, NoteArea, boolean, dots, num, one_of, percent, plot,
                      sanitize_settings, text)
from ._model import ModelBox
from ._shared import bus
from ._trialview import as_html

QUICK, ALL = "quick", "all"


def _work(learner, data, evaluate, limit, state):
    """Aprende y, si se pide, predice cada fila sin haberla visto."""
    stop = state.is_interruption_requested
    share = 50. if learner.ref.data == api.IMAGE else 5.
    with runtime.listening(progress_of(state, 0, share), stop):
        started = time.monotonic()
        model = learner(data)
        spent = time.monotonic() - started
    model.name = learner.name
    state.set_partial_result(model)
    if not evaluate:
        return None
    # lo que ya se sabe que no se puede medir no quita el modelo
    result = trial.supervised(learner.ref, data, learner.device, limit, learner.image_column,
                              progress_of(state, share, 90.), stop)
    if learner.ref.data == api.IMAGE:            # las representó al aprender, no al probarlo
        first = result.scores[0]
        result.scores[0] = replace(first, seconds=first.seconds + spent)
    y = data.Y.astype(float).ravel()
    n = result.proba.shape[1] if result.proba is not None else 0
    value, proba = np.full(len(y), np.nan), np.full((len(y), n), np.nan) if n else None
    known = ~np.isnan(y)
    value[known] = result.values
    if n:
        proba[known] = result.proba
    if not known.all():                 # las de objetivo desconocido, con todo lo aprendido
        with runtime.listening(progress_of(state, 90., 100.), stop):
            got = model(data[~known], Model.ValueProbs) if n else model(data[~known])
        if n:
            value[~known], proba[~known] = got
        else:
            value[~known] = got
    return result, value, proba


class MatrixView(QWidget):
    """Aciertos y confusiones: una fila por clase real y una columna por clase predicha."""
    MOST = 20

    def __init__(self):
        super().__init__()
        self.counts, self.names = np.zeros((0, 0)), ()
        self.setMouseTracking(True)
        self.setMinimumSize(200, 160)

    def set(self, real, predicted, names):
        ok = ~np.isnan(real) & ~np.isnan(predicted)
        n = len(names)
        self.counts = np.zeros((n, n))
        np.add.at(self.counts, (real[ok].astype(int), predicted[ok].astype(int)), 1)
        seen = np.flatnonzero(self.counts.sum(axis=0) + self.counts.sum(axis=1))
        big = np.sort(seen[np.argsort(-self.counts.sum(axis=1)[seen], kind="stable")][:self.MOST])
        self.left_out = len(seen) - len(big)
        self.counts, self.names = self.counts[np.ix_(big, big)], [names[i] for i in big]
        self.update()

    def _geometry(self):
        n, m = len(self.names), self.fontMetrics()
        left = max([m.horizontalAdvance(v) for v in (*self.names, tr("Real"))]) + 12
        left = min(left, self.width() // 3)
        top = 2 * m.height() + 8
        side_w = (self.width() - left - 8) / max(n, 1)
        side_h = (self.height() - top - 8) / max(n, 1)
        return left, top, min(side_w, 130), min(side_h, 60)

    def paintEvent(self, event):
        n = len(self.names)
        if not n:
            return
        p = QPainter(self)
        ink, back = (self.palette().color(r) for r in (QPalette.ColorRole.Text,
                                                       QPalette.ColorRole.Base))
        left, top, w, h = self._geometry()
        m, center = p.fontMetrics(), int(Qt.AlignmentFlag.AlignCenter)
        p.setPen(QColor(GREY))
        p.drawText(QRectF(left, 0, w * n, m.height() + 2), center, tr("Predicted"))
        p.drawText(QRectF(0, m.height(), left - 6, m.height() + 4),
                   int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), tr("Real"))
        rows = self.counts.sum(axis=1, keepdims=True)
        share = np.divide(self.counts, rows, out=np.zeros_like(self.counts), where=rows > 0)
        for i, name in enumerate(self.names):
            cut = lambda room: m.elidedText(name, Qt.TextElideMode.ElideRight, int(room))
            p.setPen(ink)
            p.drawText(QRectF(left + i * w, m.height() + 2, w, m.height() + 4), center,
                       cut(w - 4))
            p.drawText(QRectF(0, top + i * h, left - 6, h), int(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), cut(left - 8))
            for j in range(n):
                cell = QRectF(left + j * w, top + i * h, w, h).adjusted(1, 1, -1, -1)
                color = QColor(BLUE if i == j else "#D9822B")
                part = share[i, j]
                p.fillRect(cell, back)
                color.setAlphaF(float(min(part, 1)) * .9 + (.06 if part else 0))
                p.fillRect(cell, color)
                if m.height() < h and self.counts[i, j]:
                    p.setPen(QColor("white") if part > .55 else ink)
                    p.drawText(cell, center, "%d" % self.counts[i, j])
        p.end()

    def event(self, event):
        if event.type() == event.Type.ToolTip and len(self.names):
            left, top, w, h = self._geometry()
            j, i = int((event.pos().x() - left) // w), int((event.pos().y() - top) // h)
            if 0 <= i < len(self.names) and 0 <= j < len(self.names):
                rows = self.counts[i].sum()
                QToolTip.showText(event.globalPos(), tr("{} rows of {} predicted as {} ({})").format(
                    int(self.counts[i, j]), self.names[i], self.names[j],
                    percent(self.counts[i, j] / rows if rows else 0, 1)), self)
            else:
                QToolTip.hideText()
            return True
        return super().event(event)


class OWFoundationLearner(FundWidget):
    name = "Foundation Learner"
    description = "Classify or predict values with a pretrained model, from tables or images."
    icon = "icons/foundationlearner.svg"
    priority = 20
    keywords = ["foundation", "tabicl", "tabpfn", "tabfm", "dinov2", "classification",
                "regression", "clasificar", "predecir"]

    class Inputs:
        data = Input("Data", Table)
        model = Input("Foundation Model", api.ModelRef)

    class Outputs:
        learner = Output("Learner", Learner, dynamic=False)
        model = Output("Model", Model, dynamic=False)
        predictions = Output("Predictions", Table)

    saved_model = Setting(None)               # referencia, sin rutas ni pesos
    learner_name = Setting("", schema_only=True)
    device = Setting("auto")
    evaluate = Setting(True)
    rows = Setting(QUICK)
    image_column = Setting("", schema_only=True)

    def __init__(self):
        super().__init__()
        sanitize_settings(self, {
            "device": one_of(("auto", "cpu", "gpu")), "evaluate": boolean, "learner_name": text,
            "rows": one_of((QUICK, ALL)), "image_column": text})
        self.data = self.learner = self.outcome = None
        self.given, self.was_ready = None, None

        box = self.tbox(self.controlArea, "Model")
        self.model_box = ModelBox([api.TABLE, api.IMAGE], self.saved_model,
                                  lambda ref: ref.data != api.IMAGE or ref.embeds)
        self.model_box.changed.connect(self._other_model)
        box.layout().addWidget(self.model_box)

        box = self.tbox(self.controlArea, "Options")
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        box.layout().addLayout(form)
        self.name_edit = QLineEdit(self.learner_name)
        self.name_edit.editingFinished.connect(self._renamed)
        self.device_combo = self.tchoice("device", [
            ("auto", "The fastest"), ("gpu", "Graphics card"), ("cpu", "Processor")], self.restart)
        self.image_combo = QComboBox()
        self.image_combo.activated.connect(self._other_column)
        self.image_label = QLabel()
        for key, w, label in (("Name:", self.name_edit, QLabel()),
                              ("Run on:", self.device_combo, QLabel()),
                              ("Images:", self.image_combo, self.image_label)):
            self.bind(label.setText, key)
            form.addRow(label, w)

        box = self.tbox(self.controlArea, "Try it with these data")
        self.evaluate_check = QCheckBox()
        self.evaluate_check.setChecked(self.evaluate)
        self.bind(self.evaluate_check.setText, "Predict each row without having seen it")
        self.evaluate_check.toggled.connect(self._evaluate_set)
        box.layout().addWidget(self.evaluate_check)
        self.rows_combo = self.tchoice("rows", [
            (QUICK, lambda: tr("Up to {} rows, at random").format(
                num(trial.SAMPLE, 0))),
            (ALL, "All the rows")], self.restart)
        box.layout().addWidget(self.rows_combo)
        row = QHBoxLayout()
        self.stop_button, self.go_button = QPushButton(), QPushButton()
        for b, key, call in ((self.stop_button, "Stop", self.stop),
                             (self.go_button, "Compute", self.restart)):
            b.setAutoDefault(False)
            self.bind(b.setText, key)
            b.clicked.connect(call)
            row.addWidget(b)
        box.layout().addLayout(row)
        gui.rubber(self.controlArea)

        self.note = Note()
        self.mainArea.layout().addWidget(NoteArea(self.note))
        self.matrix = MatrixView()
        self.scatter = plot()
        self.views = QStackedWidget()
        for w in (QWidget(), self.matrix, self.scatter):
            self.views.addWidget(w)
        self.views.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
        self.mainArea.layout().addWidget(self.views, 1)
        bus.changed.connect(self._store_changed)
        self.i18n_init("foundationlearner")
        self.busy(False)
        self._show_columns()
        self.retranslate_dynamic()
        self.restart()

    def sizeHint(self):
        return QSize(880, 600)

    # - entradas -
    @Inputs.data
    def set_data(self, data):
        self.data = data

    @Inputs.model
    def set_model(self, ref):
        self.given = ref

    def handleNewSignals(self):
        found = images.columns(self.data) if self.data is not None else []
        kinds = [api.TABLE, api.IMAGE]
        if self.data is not None:
            kinds = [api.TABLE] * bool(self.data.domain.attributes) + [api.IMAGE] * bool(found)
        self.model_box.blockSignals(True)          # se empieza una vez, con todo puesto
        self.model_box.set_kind(kinds[0] if kinds else api.TABLE, kinds)
        self.model_box.connect_model(self.given)
        self.model_box.blockSignals(False)
        self._show_columns()
        self.restart()

    # - controles -
    def _other_model(self):
        self.saved_model = self.model_box.saved
        self.restart()

    def _other_column(self, i):
        self.image_column = self.image_combo.itemData(i)
        self.restart()

    def _show_columns(self):
        found = images.columns(self.data) if self.data is not None else []
        self.image_combo.clear()
        for v in found:
            self.image_combo.addItem(v.name, v.name)
        names = [v.name for v in found]
        if self.image_column in names:
            self.image_combo.setCurrentIndex(names.index(self.image_column))
        shown = len(found) > 1 and self.model_box.ref.data == api.IMAGE
        self.image_combo.setVisible(shown)
        self.image_label.setVisible(shown)

    def _evaluate_set(self, on):
        self.evaluate = on
        self.rows_combo.setEnabled(on)
        self.restart()

    def _renamed(self):
        if self.name_edit.text().strip() != self.learner_name:
            self.learner_name = self.name_edit.text().strip()
            self.restart()

    def _store_changed(self):
        """Se ha descargado el modelo, o se ha borrado desde otro widget."""
        if self.model_box.ready != self.was_ready:
            self.restart()

    # - calcular -
    def restart(self):
        """Con lo que hay ahora: el Learner sale al momento; el modelo y la prueba, después."""
        self.halt()
        self.clear_notes()
        self.outcome = None
        ref, self.was_ready = self.model_box.ref, self.model_box.ready
        self.name_edit.setPlaceholderText(ref.name)
        self._show_columns()
        self.learner = None
        self.Outputs.model.send(None)
        self.Outputs.predictions.send(None)
        if self.was_ready:
            self.learner = FoundationLearner(ref, self.device, self.image_column)
            self.learner.name = self.learner_name or ref.name
        self.Outputs.learner.send(self.learner)
        if self.data is not None:
            problem = FoundationLearner(ref).problem(self.data.domain)
            if problem is None and not np.isfinite(self.data.Y.astype(float)).any():
                problem = ModelError("The model needs at least two rows with a known target.")
            if problem is not None:
                self.problem(problem)
            else:
                notes = trial.advice(self._limits(ref), ref, self.data)
                if notes:
                    self.show_localized(self.Warning.note, notes[0])
                if ref.data == api.IMAGE and not self.data.domain.attributes:
                    self.say(self.Information.note, "Test & Score does not accept a table with "
                             "only images: pass it through Foundation Embeddings first.")
                if self.learner is not None:
                    self.launch(_work, self.learner, self.data, self.evaluate,
                                trial.SAMPLE if self.rows == QUICK else None)
        self.show_result()

    @staticmethod
    def _limits(ref):
        """Del catálogo, aunque no esté descargado: se avisa antes de descargarlo."""
        entry = next((e for e in models().catalog if e.version_id == ref.version), None)
        return entry.limits if entry is not None else trial.models_limits(ref)

    def stop(self):
        self.halt()
        self.show_result()

    def busy(self, value):
        self.stop_button.setVisible(value)
        self.go_button.setVisible(not value)
        self.go_button.setEnabled(self.data is not None and self.model_box.ready)

    def on_partial_result(self, model):
        self.Outputs.model.send(model)

    def completed(self, result):
        self.outcome = result
        if result is not None:
            self.Outputs.predictions.send(self._table(*result[1:]))
        self.show_result()

    def failed(self):
        self.show_result()

    def onDeleteWidget(self):
        bus.changed.disconnect(self._store_changed)
        self.model_box.shutdown()
        super().onDeleteWidget()

    # - vistas -
    def retranslate_dynamic(self):
        self.model_box.retranslate()
        self.show_result()

    def show_result(self):
        if self.outcome is None:
            self.views.setCurrentIndex(0)
            if self.task is not None:
                self.note.setText(tr("Computing…"))
            elif not self.model_box.ready:
                self.note.setText(tr("The model is not ready yet: see the panel on the left."))
            elif self.data is None:
                self.note.setText(tr("Connect data to try the model here, or connect this widget "
                                     "to Test & Score."))
            else:
                self.note.setText("")
            return
        result, value, _ = self.outcome
        self.note.setText(as_html(result, 260))
        real = self.data.Y.astype(float).ravel()
        target = self.data.domain.class_var
        if target.is_discrete:
            self.matrix.set(real, value, target.values)
            self.views.setCurrentWidget(self.matrix)
        else:
            self._draw_scatter(real, value, target.name)
            self.views.setCurrentWidget(self.scatter)

    def _draw_scatter(self, real, value, name):
        ok = np.flatnonzero(np.isfinite(real) & np.isfinite(value))
        if len(ok) > 5000:
            ok = np.sort(np.random.default_rng(0).choice(ok, 5000, replace=False))
        self.scatter.clear()
        self.scatter.setLabel("bottom", tr("Real: {}").format(name))
        self.scatter.setLabel("left", tr("Predicted"))
        if not len(ok):
            return
        low = min(real[ok].min(), value[ok].min())
        high = max(real[ok].max(), value[ok].max())
        self.scatter.plot([low, high], [low, high], pen=QColor(GREY))
        self.scatter.addItem(dots(real[ok], value[ok], BLUE, 6, 120))

    # - salida -
    def _table(self, value, proba):
        """Los datos con la predicción de cada fila, como las que da Predictions."""
        d, target = self.data.domain, self.data.domain.class_var
        name = get_unique_names(d, self.learner.name)
        if target.is_discrete:
            new = [DiscreteVariable(name, target.values)] + [
                ContinuousVariable(get_unique_names(d, "%s (%s)" % (name, v)))
                for v in target.values]
            columns = np.column_stack([value, proba])
        else:
            new, columns = [ContinuousVariable(name, target.number_of_decimals + 1)], value[:, None]
        out = self.data.transform(Domain(d.attributes, d.class_vars, d.metas + tuple(new)))
        with out.unlocked(out.metas):
            for i in range(len(new)):
                out.metas[:, len(d.metas) + i] = columns[:, i]
        out.name = self.data.name
        return out

    def send_report(self):
        ref = self.model_box.ref
        self.report_items(((tr("Model"), ref.name), (tr("Licence"), ref.licence),
                           (tr("Name"), self.learner_name or ref.name)))
        if self.data is not None:
            self.report_data(tr("Data"), self.data)
        if self.outcome is not None:
            self.report_name(tr("Tried with your data"))
            self.report_raw(as_html(self.outcome[0]))


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWFoundationLearner).run(Table("heart_disease"))
