# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Foundation Evaluation: medir modelos con los datos del usuario, siempre con sus referencias."""
import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import QSignalBlocker, QSize, Qt
from AnyQt.QtGui import QColor
from AnyQt.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLabel, QPushButton,
                             QScrollArea, QSizePolicy, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from Orange.evaluation import Results
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, MultiInput, Output

from .. import api, evaluate, forecaster, images, scores, series, trial
from ..core import evaluations
from ..i18n import localized, msg_text, say, tr
from ..runtime import models
from ._base import FundWidget, progress_of
from ._common import (BLUE, GREEN, GREY, ORANGE, RED, Note, boolean, esc, number, one_of, plot,
                      sanitize_settings, seconds, text)
from ._evaluationview import (conclusion, cost_html, metric_title, outcome_html, repeat_html,
                              report_html, show, who)
from ._model import ModelBox
from ._shared import bus
from .owfoundationforecaster import MAX_HORIZON, ColumnList, _name, _names

RESULTS, CHART, SAVED = range(3)
RELIABILITY, STEPS, CUTS = "reliability", "steps", "cuts"
COLORS = (BLUE, ORANGE, GREEN, RED, "#7A4FB5", "#2A9D8F")
LONG = 600                     # segundos a partir de los que se propone medir con menos filas


def _work(run, kind, data, setup, refs, main, state):
    """Prepara los cortes, si hacen falta, y calcula. Da lo que va saliendo tras cada corte."""
    stop = state.is_interruption_requested
    if run is None:
        plan = evaluate.Plan.make(kind, data, setup, progress_of(state, 0., 5.), stop)
        run = evaluate.Evaluation(plan, refs)
    state.set_partial_result((run, None, None))
    tell = progress_of(state, 5., 100.)
    run.run(tell, stop, lambda: state.set_partial_result((run, run.outcome(main), run.remaining())))
    return "evaluated", run


def _repeat(report, ref, data, state):
    return "repeated", evaluate.repeat(report, ref, data, progress_of(state),
                                       state.is_interruption_requested)


class OWFoundationEvaluation(FundWidget):
    name = "Foundation Evaluation"
    description = "Measure pretrained models with your data, always next to simple references."
    icon = "icons/foundationevaluation.svg"
    priority = 60
    keywords = ["foundation", "evaluate", "score", "benchmark", "cross validation", "significance",
                "evaluar", "metricas", "validar"]

    class Inputs:
        data = Input("Data", Table)
        models = MultiInput("Foundation Model", api.ModelRef)

    class Outputs:
        results = Output("Evaluation Results", Results)
        scores = Output("Scores", Table)

    saved_model = Setting(None)                     # referencia, sin rutas ni pesos
    folds = Setting(5)
    repeats = Setting(2)
    seed = Setting(0)
    sampled = Setting(False)
    rows = Setting(2000)
    horizon = Setting(12)
    origins = Setting(3)
    device = Setting("auto")
    main_classification = Setting(scores.MAIN["classification"][0])
    main_regression = Setting(scores.MAIN["regression"][0])
    main_forecast = Setting(scores.MAIN["forecast"][0])
    chart_kind = Setting(RELIABILITY)
    group = Setting("", schema_only=True)           # grupo de filas que no se reparte
    by = Setting(None, schema_only=True)            # series: None, la que convenga; "", ninguna
    targets = Setting(None, schema_only=True)       # None: lo que convenga
    image_column = Setting("", schema_only=True)

    def __init__(self):
        super().__init__()
        whole = lambda low, high: number(low, high, int)
        sanitize_settings(self, {
            "folds": whole(2, 20), "repeats": whole(1, 20), "seed": whole(0, 9999),
            "sampled": boolean, "rows": whole(trial.MIN_ROWS, 10 ** 7), "origins": whole(1, 20),
            "horizon": whole(1, MAX_HORIZON), "device": one_of(("auto", "cpu", "gpu")),
            "chart_kind": one_of((RELIABILITY, STEPS, CUTS)), "group": text, "by": _name,
            "targets": _names, "image_column": text, **{
                "main_" + t: one_of(scores.MAIN[t]) for t in scores.MAIN}})
        self.data = self.kind = self.trouble = None
        self.given = []                             # los modelos conectados
        self.run = self.outcome = self.left = self.repeated = None
        self.saved_as = set()                       # (modelo, medida) ya anotados de esta evaluación
        self.job = self.repeating = None            # "evaluated" o "repeated", y de qué modelo

        box = self.tbox(self.controlArea, "Models")
        self.model_box = ModelBox([api.TABLE, api.IMAGE, api.SERIES], self.saved_model,
                                  lambda ref: ref.data != api.IMAGE or ref.embeds)
        self.model_box.changed.connect(self._other_model)
        self.model_box.ready_now.connect(self.show_all)
        self.models_note = Note()
        box.layout().addWidget(self.model_box)
        box.layout().addWidget(self.models_note)

        self.divide_box = self.tbox(self.controlArea, "How to divide the data")
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.divide_box.layout().addLayout(form)
        self.group_combo, self.image_combo, self.by_combo = QComboBox(), QComboBox(), QComboBox()
        self.target_list = ColumnList(self._other_targets)
        for combo in (self.group_combo, self.image_combo, self.by_combo):
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
        self.group_combo.activated.connect(lambda i: self._set("group", self.group_combo.itemData(i)))
        self.image_combo.activated.connect(
            lambda i: self._set("image_column", self.image_combo.itemData(i)))
        self.by_combo.activated.connect(lambda i: self._set("by", self.by_combo.itemData(i)))
        self.device_combo = self.tchoice("device", [
            ("auto", "The fastest"), ("gpu", "Graphics card"), ("cpu", "Processor")], self.show_all)
        rows_kind, series_kind = (api.TABLE, api.IMAGE), (api.SERIES,)
        self.lines = []                             # (etiqueta, control, para qué datos)
        for key, w, kinds, tip in (
                ("Columns:", self.target_list, series_kind, ""),
                ("One for each:", self.by_combo, series_kind, ""),
                ("Steps ahead:", self._spin("horizon", 1, MAX_HORIZON), series_kind, ""),
                ("Origins:", self._spin("origins", 1, 20), series_kind,
                 "How many times each series is cut and its next steps are forecast. No origin sees "
                 "what comes after it."),
                ("Parts:", self._spin("folds", 2, 20), rows_kind,
                 "Each part is predicted by a model that learns from the others."),
                ("Repetitions:", self._spin("repeats", 1, 20), rows_kind,
                 "How many times all the data is divided again, in another way."),
                ("Keep together:", self.group_combo, rows_kind,
                 "Rows with the same value in this column (a patient, a shop…) always go in the "
                 "same part, and the column is not used to predict."),
                ("Images:", self.image_combo, (api.IMAGE,), ""),
                ("Seed:", self._spin("seed", 0, 9999), rows_kind,
                 "The same seed divides the same data in the same way."),
                ("Run on:", self.device_combo, rows_kind + series_kind, "")):
            label = QLabel()
            self.bind(label.setText, key)
            if tip:
                for x in (label, w):
                    self.bind(x.setToolTip, tip)
            form.addRow(label, w)
            self.lines.append((label, w, kinds))
        row = QHBoxLayout()
        self.sample_check, self.rows_spin = QCheckBox(), self._spin("rows", trial.MIN_ROWS, 10 ** 7)
        self.bind(self.sample_check.setText, "Fewer rows, at random:")
        self.sample_check.setChecked(self.sampled)
        self.sample_check.toggled.connect(self._sampled_set)
        self.rows_spin.setSingleStep(500)
        row.addWidget(self.sample_check)
        row.addWidget(self.rows_spin, 1)
        self.divide_box.layout().addLayout(row)

        self.time_note = Note()
        self.go_button, self.stop_button = self._button("Evaluate", self.evaluate), self._button(
            "Stop", self.stop)
        for w in (self.time_note, self.go_button, self.stop_button):
            self.controlArea.layout().addWidget(w)
        gui.rubber(self.controlArea)

        self.tabs = QTabWidget()
        self.mainArea.layout().addWidget(self.tabs)
        self.result_note, self.saved_note = Note(), Note()
        self.main_combo, self.chart_combo, self.which_combo = QComboBox(), QComboBox(), QComboBox()
        self.main_combo.activated.connect(self._other_main)
        self.chart_combo.activated.connect(self._other_chart)
        self.which_combo.activated.connect(lambda _: self._show_saved())
        self.compare_label = QLabel()
        self.bind(self.compare_label.setText, "Compare by:")
        self.stale_note = Note()
        page, lay = self._page(self.result_note)
        lay.insertLayout(0, self._row(self.compare_label, self.main_combo))
        lay.insertWidget(1, self.stale_note)
        self.tabs.addTab(page, "")
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.addLayout(self._row(self.chart_combo))
        self.legend = Note()
        lay.addWidget(self.legend)
        self.chart = plot()
        self.chart.setMinimumHeight(140)
        self.chart.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
        lay.addWidget(self.chart, 1)
        self.tabs.addTab(page, "")
        page, lay = self._page(self.saved_note)
        self.save_button = self._button("Save this evaluation in the model", self.save)
        self.valid_button = self._button("Mark as validated", self.validate)
        self.repeat_button = self._button("Repeat the last one saved", self.repeat)
        self.why_note = Note()
        lay.insertLayout(0, self._row(self.which_combo))
        lay.insertLayout(1, self._row(self.save_button, self.valid_button, self.repeat_button))
        lay.insertWidget(2, self.why_note)
        self.tabs.addTab(page, "")
        for i, key in enumerate(("Result", "Chart", "Saved evaluations")):
            self.bind(lambda t, i=i: self.tabs.setTabText(i, t), key)
        bus.changed.connect(self._store_changed)
        self.i18n_init("foundationevaluation")
        self.busy(False)
        self.handleNewSignals()

    def sizeHint(self):
        return QSize(1080, 700)

    # - piezas -
    def _spin(self, attr, low, high):
        spin = QSpinBox()
        spin.setRange(low, high)
        spin.setValue(getattr(self, attr))
        spin.setKeyboardTracking(False)
        spin.valueChanged.connect(lambda v: self._set(attr, v))
        return spin

    def _button(self, key, call):
        b = QPushButton()
        b.setAutoDefault(False)
        self.bind(b.setText, key)
        b.clicked.connect(lambda: call())
        return b

    @staticmethod
    def _row(*widgets):
        row = QHBoxLayout()
        for w in widgets:
            row.addWidget(w)
        row.addStretch(1)
        return row

    @staticmethod
    def _page(note):
        """``(página, su diseño)`` con una nota que se desplaza si no cabe."""
        page, scroll = QWidget(), QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(note)
        for w in (scroll.viewport(), note):
            w.setAutoFillBackground(False)
        note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        note.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        note.setContentsMargins(0, 0, 14, 0)          # en macOS la barra se pinta encima
        lay = QVBoxLayout(page)
        lay.addWidget(scroll, 1)
        return page, lay

    # - entradas -
    @Inputs.data
    def set_data(self, data):
        if data is not self.data:
            self._forget()
        self.data = data

    @Inputs.models
    def set_model(self, index, ref):
        self.given[index] = ref

    @Inputs.models.insert
    def insert_model(self, index, ref):
        self.given.insert(index, ref)

    @Inputs.models.remove
    def remove_model(self, index):
        self.given.pop(index)

    def _forget(self):
        """Vacía la ventana, y con ella las salidas: lo enviado era de lo que se olvida."""
        self.halt()
        there = self.run is not None
        self.run = self.outcome = self.left = self.repeated = None
        self.saved_as = set()
        self.clear_notes()
        if there:
            self._send()

    @property
    def refs(self):
        found = {r.version: r for r in self.given if r is not None}
        return list(found.values()) or [self.model_box.ref]

    def handleNewSignals(self):
        connected = any(r is not None for r in self.given)
        self.model_box.setVisible(not connected)
        kinds = [api.TABLE, api.IMAGE, api.SERIES]
        if self.data is not None and not connected:
            likely = trial.kind_of(self.data)
            kinds = [likely] + [k for k in kinds if k != likely and self._fits(k)]
            self.model_box.blockSignals(True)       # se mira todo una vez, al final
            self.model_box.set_kind(kinds[0], kinds)
            self.model_box.blockSignals(False)
        self._models_changed()

    def _fits(self, kind):
        d = self.data.domain
        if kind == api.SERIES:
            return bool(series.numeric(d))
        return d.class_var is not None and bool(
            d.attributes if kind == api.TABLE else images.columns(self.data))

    def _models_changed(self):
        """Con otros modelos: lo calculado de los que siguen, y las referencias, se conserva."""
        refs, before, self.trouble = self.refs, self.trouble, None
        if self.data is not None:
            problems = [trial.admits(r, self.data) for r in refs]
            fit = [r.data for r, p in zip(refs, problems) if p is None]
            kind = fit[0] if fit else refs[0].data
            self.trouble = None if fit else problems[0]
            if kind != self.kind and self.run is not None:
                self._forget()
            self.kind = kind
        else:
            self.kind = refs[0].data
        if self.run is not None and (
                [c.key for c in self.run.models] != [r.version for r in refs]
                or (before is None) != (self.trouble is None)):
            self.halt()
            self.run = self.run.fork(refs)
            self._summarize()
        elif self.run is None and self.task is not None:
            self.halt()                             # aún partía los datos, para otros modelos
        self._show_columns()
        self.show_all()

    def _other_model(self):
        self.saved_model = self.model_box.saved
        if not any(r is not None for r in self.given):
            self._models_changed()

    def _store_changed(self):
        self.show_all()

    # - ajustes -
    def _set(self, attr, value):
        if getattr(self, attr) != value:
            setattr(self, attr, value)
            self.show_all()

    def _sampled_set(self, on):
        self._set("sampled", on)

    def _other_targets(self):
        self.targets = self.target_list.chosen()
        self._later(self.show_all)

    def _columns(self):
        """Series: ``(objetivos, tiempo, columna que las distingue)`` elegidos o por defecto."""
        time = series.time_variable(self.data)
        possible = series.numeric(self.data.domain)
        targets = [v for v in possible if v.name in (self.targets or ())]
        if not targets and self.targets != []:
            targets = possible[:1]
        by = next((v for v in forecaster.groups(self.data) if v.name == self.by), None)
        if by is None and self.by != "":
            by = forecaster.guess_group(self.data, time)
        return targets, time, by

    def _show_columns(self):
        there, data = self.data is not None, self.data
        shown = set()
        if there and self.kind == api.SERIES:
            targets, _, by = self._columns()
            columns = forecaster.groups(data)
            self.target_list.fill(series.numeric(data.domain), [v.name for v in targets])
            self._fill(self.by_combo, tr("(only one)"), columns, by.name if by is not None else "")
            shown = {self.target_list} | ({self.by_combo} if columns else set())
        elif there:
            columns = [v for v in data.domain.attributes + data.domain.metas
                       if v.is_discrete or v.is_string or v.is_continuous]
            columns = [v for v in columns if v not in images.columns(data)]
            self._fill(self.group_combo, tr("(nothing)"), columns, self.group)
            found = images.columns(data)
            self._fill(self.image_combo, None, found, self.image_column)
            shown = {self.group_combo} | ({self.image_combo} if len(found) > 1 else set())
        special = {self.target_list, self.by_combo, self.group_combo, self.image_combo}
        for label, w, kinds in self.lines:
            on = self.kind in kinds and (w not in special or w in shown)
            label.setVisible(on)
            w.setVisible(on)
        for w in (self.sample_check, self.rows_spin):
            w.setVisible(self.kind != api.SERIES)

    @staticmethod
    def _fill(combo, first, columns, name):
        with QSignalBlocker(combo):
            combo.clear()
            if first is not None:
                combo.addItem(first, "")
            for v in columns:
                combo.addItem(gui.attributeIconDict[v], v.name, v.name)
            combo.setCurrentIndex(max(combo.findData(name), 0))

    def setup(self):
        """Lo elegido, para los datos que hay."""
        if self.kind == api.SERIES:
            targets, time, by = self._columns()
            return evaluate.Setup(
                horizon=self.horizon, origins=self.origins, targets=tuple(v.name for v in targets),
                time=time.name if time is not None else "", by=by.name if by is not None else "",
                device=self.device)
        names = {v.name for v in self.data.domain.attributes + self.data.domain.metas}
        image = ""
        if self.kind == api.IMAGE:
            found = [v.name for v in images.columns(self.data)]
            image = self.image_column if self.image_column in found else (found or [""])[0]
        return evaluate.Setup(
            self.folds, self.repeats, self.seed, self.rows if self.sampled else None,
            self.group if self.group in names else "", image, device=self.device)

    @property
    def main(self):
        return getattr(self, "main_" + self.task_name)

    @property
    def task_name(self):
        if self.run is not None:
            return self.run.plan.task
        if self.kind == api.SERIES:
            return api.FORECAST
        cv = self.data.domain.class_var if self.data is not None else None
        return api.REGRESSION if cv is not None and cv.is_continuous else api.CLASSIFICATION

    @property
    def stale(self):
        """Si lo que se enseña es de otros ajustes."""
        return self.run is not None and self.data is not None and self.run.plan.setup != self.setup()

    # - calcular -
    def evaluate(self):
        """Empieza, sigue lo que se paró o vuelve a intentar lo que falló."""
        if self.data is None or self.trouble is not None or self.task is not None:
            return
        self.clear_notes()
        if self.stale:
            self._forget()
        if self.run is not None:
            self.run = self.run.fork(self.refs)
            if not self.run.pending:
                self.run.retry()
        self.repeated, self.job = None, "evaluated"
        self.launch(_work, self.run, self.kind, self.data, self.setup(), self.refs, self.main)
        self.show_all()

    def stop(self):
        """Lo que ha terminado se conserva; ``evaluate`` sigue por ahí."""
        self.halt()
        if self.job == "evaluated" and self.run is not None:
            self.run = self.run.fork(self.refs)
        self._summarize()
        self.show_all()

    def on_partial_result(self, result):
        run, outcome, self.left = result
        self.run = run
        if outcome is not None:
            self.outcome = outcome
        self.show_all()

    def completed(self, result):
        kind, value = result
        if kind == "repeated":
            self.repeated = (self.repeating, value)
            self.show_all()
            return
        self.run, self.left = value, None
        self._summarize()
        self.show_all()

    def failed(self):
        self._summarize()
        self.show_all()

    def _summarize(self):
        """Lo que se enseña y lo que se envía, siempre a la vez."""
        self.outcome = None if self.run is None or self.trouble is not None else \
            self.run.outcome(self.main)
        self._send()

    def _send(self):
        there = self.outcome is not None and self.outcome.done > 0
        self.Outputs.results.send(self.run.results() if there else None)
        self.Outputs.scores.send(self.scores_table() if there else None)

    def busy(self, value):
        self.stop_button.setVisible(value)
        self.go_button.setVisible(not value)
        if not value:
            self.left = None

    def scores_table(self):
        """Una fila por modelo y referencia; lo que falla, sin cifras y con su causa."""
        o = self.outcome
        keys = [k for k in scores.OF_TASK[o.task] if any(k in r.metrics for r in o.rows)]
        cols = [ContinuousVariable(scores.METRICS[k][0], number_of_decimals=4) for k in keys] + [
            ContinuousVariable("Improvement on the best reference", number_of_decimals=4),
            ContinuousVariable("p", number_of_decimals=4),
            ContinuousVariable("Learning (s)", number_of_decimals=3),
            ContinuousVariable("Predicting (s)", number_of_decimals=3)]
        metas = [StringVariable("Name"), DiscreteVariable("Kind", ("Model", "Reference")),
                 StringVariable("Failure")]
        nan, x, m = np.nan, [], []
        for r in o.rows:
            c = o.against(r.who.key)
            x.append([r.metrics.get(k, nan) for k in keys] + [
                nan if v is None else v for v in (
                    c and c.difference.value, c and c.difference.p, r.learn, r.predict)])
            m.append([r.who.name, float(r.who.ref is None),
                      "" if r.failure is None else str(r.failure)])
        out = Table.from_numpy(Domain(cols, None, metas), np.array(x, dtype=float), None,
                               np.array(m, dtype=object))
        out.name = self.Outputs.scores.name
        return out

    # - vistas -
    def retranslate_dynamic(self):
        self.model_box.retranslate()
        self._show_columns()
        self.show_all()

    def show_all(self):
        self._show_models()
        self._show_time()
        self._show_result()
        self._show_chart()
        self._show_saved()

    def _show_models(self):
        given = {r.version: r for r in self.given if r is not None}
        here = {m["id"] for m in models().store.versions()} if given else set()
        self.models_note.setText("<br>".join(
            "<b>%s</b>%s" % (esc(r.name), "" if v in here else
                             " <span style='color:%s'>%s</span>" % (ORANGE, esc(tr(
                                 "is not on this computer: get it in Model Explorer"))))
            for v, r in given.items()))
        self.models_note.setVisible(bool(given))

    @property
    def startable(self):
        given = any(r is not None for r in self.given)
        return self.data is not None and self.trouble is None and (given or self.model_box.ready)

    def _show_time(self):
        """El botón dice qué va a hacer, y encima, cuánto puede tardar."""
        run, note, key = self.run, "", "Evaluate"
        self.go_button.setEnabled(self.startable)
        if self.task is not None:
            if self.job == "evaluated" and self.left:
                note = tr("About {} left.").format(seconds(self.left))
            elif self.job == "evaluated":
                note = tr("The time left will be known after the first cut.")
        elif self.startable:
            stale = self.stale
            if run is not None and not stale and run.pending:
                key, left = "Continue", run.remaining()
                note = say("{} calculations left.", len(run.pending)) + (
                    " " + tr("About {} left.").format(seconds(left)) if left else "")
            elif run is not None and not stale and run.failures:
                key = "Try again what failed"
            elif run is not None and not stale:
                note = tr("Finished.")
                self.go_button.setEnabled(False)
            else:
                about = self._estimate()
                note = tr("It will take about {}.").format(seconds(about))
                if about > LONG and self.kind != api.SERIES and not self.sampled:
                    note += " " + tr("With fewer rows it takes less.")
        self.go_button.setText(tr(key))
        self.time_note.setText(esc(note))
        self.time_note.setVisible(bool(note))

    def _estimate(self):
        d, refs = self.data.domain, self.refs
        if self.kind == api.SERIES:
            targets, time, by = self._columns()
            many = len(targets) * (1 if by is None else len(np.unique(
                series.codes(self.data, by)[1][:100000])))
            return evaluate.estimate(self.kind, self.setup(), refs, many,
                                     length=len(self.data) * len(targets) / max(many, 1),
                                     cycle=series.longest_cycle(self.data, time))
        return evaluate.estimate(
            self.kind, self.setup(), refs, int(np.isfinite(self.data.Y.astype(float)).sum()),
            len(d.attributes), len(d.class_var.values) if d.class_var.is_discrete else 0)

    def _show_result(self):
        task, main = self.task_name, self.main
        with QSignalBlocker(self.main_combo):
            self.main_combo.clear()
            for k in scores.MAIN[task]:
                self.main_combo.addItem(metric_title(k), k)
            self.main_combo.setCurrentIndex(self.main_combo.findData(main))
        for w in (self.main_combo, self.compare_label):
            w.setVisible(self.outcome is not None)
        stale = self.outcome is not None and self.task is None and self.stale
        self.stale_note.setText("<span style='color:%s'>%s</span>" % (ORANGE, esc(tr(
            "These results are of the previous settings: press Evaluate to redo them."))))
        self.stale_note.setVisible(stale)
        show(self.result_note, "<br><br>".join(self.result_lines()))

    def result_lines(self):
        if self.data is None:
            return [esc(tr("Connect the data to evaluate the models with."))]
        if self.trouble is not None:
            return ["<span style='color:%s'>%s</span>" % (RED, esc(msg_text(self.trouble)))]
        lines = []
        if self.outcome is not None:
            lines += outcome_html(self.outcome)
            lines.append(cost_html(self.outcome))
        elif self.task is not None and self.job == "evaluated":
            lines.append(esc(tr("Computing…")))
        else:
            lines.append(esc(tr(
                "Press Evaluate: each model is measured with the same cuts as {}.").format(
                    ", ".join(tr(n) for n in self._references()))))
        notes = [] if self.outcome is None else [msg_text(n) for n in self.outcome.notes]
        lines += ["<span style='color:%s'>%s</span>" % (ORANGE, "<br>".join(map(esc, notes)))] \
            if notes else []
        lines += self._trained()
        return [v for v in lines if v]

    def _references(self):
        if self.kind == api.SERIES:
            return evaluate.references.forecasting(True)
        return evaluate.references.supervised(self.task_name == api.CLASSIFICATION)

    def _trained(self):
        """Con qué se entrenó cada modelo: si los datos son públicos, puede haberlos visto."""
        out = []
        for r in self.refs:
            entry = self._entry(r)
            if entry is not None and entry.trained_on:
                out.append("%s: %s" % (r.name, localized(entry.trained_on)))
        if not out:
            return []
        return ["<b>%s</b><br>%s<br><span style='color:%s'>%s</span>" % (
            esc(tr("What they were trained on")), "<br>".join(map(esc, out)), GREY, esc(tr(
                "If your data is public, it may be in there. A model that has already seen it does "
                "better here than it would with new data.")))]

    @staticmethod
    def _entry(ref):
        """La del catálogo de un modelo o, si es una versión propia, la de su base."""
        m = models()
        version, seen = ref.version, set()
        while version and version not in seen:
            seen.add(version)
            entry = next((e for e in m.catalog if e.version_id == version), None)
            if entry is not None:
                return entry
            try:
                version = m.store.get(version)["base"]
            except api.StoreError:
                return None
        return None

    def _other_main(self, i):
        setattr(self, "main_" + self.task_name, self.main_combo.itemData(i))
        if self.task is None:
            self._summarize()
        self.show_all()

    # - gráfico -
    def _other_chart(self, i):
        self.chart_kind = self.chart_combo.itemData(i)
        self._show_chart()

    def _show_chart(self):
        kinds = [(RELIABILITY, "Is it as sure as it says?")] + (
            [(STEPS, "Error at each step ahead")] if self.task_name == api.FORECAST else []) + [
                (CUTS, "Each series" if self.task_name == api.FORECAST else "Each cut")]
        kind = self.chart_kind if self.chart_kind in dict(kinds) else kinds[0][0]
        with QSignalBlocker(self.chart_combo):
            self.chart_combo.clear()
            for k, key in kinds:
                self.chart_combo.addItem(tr(key), k)
            self.chart_combo.setCurrentIndex(self.chart_combo.findData(kind))
        self.chart.clear()
        there = self.task is None and self.outcome is not None and self.outcome.done > 0
        self.chart.setVisible(there)
        self.chart_combo.setVisible(there)
        if not there:
            self.legend.setText(esc(tr("Computing…") if self.task is not None else
                                    tr("The charts appear when the evaluation finishes.")))
            return
        self._draw(kind)

    def shown(self):
        """``[(fila, color)]`` de lo que se dibuja: los modelos y la mejor referencia, en gris."""
        o = self.outcome
        mine = [r for r in o.rows if r.who.ref is not None and r.metrics]
        out = [(r, COLORS[i % len(COLORS)]) for i, r in enumerate(mine)]
        return out + [(r, GREY) for r in o.rows if r.who.key == o.best]

    def _draw(self, kind):
        lines, missing = [], []
        for r, color in self.shown():
            curve = self._curve(kind, r)
            if curve is None:
                missing.append(who(r))
                continue
            lines.append((who(r), color))
            x, y = curve
            pen = None if kind == CUTS else pg.mkPen(color, width=2)
            self.chart.plot(x, y, pen=pen, symbol="o", symbolSize=6, symbolPen=None,
                            symbolBrush=QColor(color))
        self.chart.enableAutoRange()
        if kind == RELIABILITY and lines:
            self.chart.plot([0, 1], [0, 1], pen=pg.mkPen(GREY, style=Qt.PenStyle.DashLine))
        task = self.outcome.task
        titles = {
            RELIABILITY: (tr("How sure it was"), tr("How often it was right"), tr(
                "On the dashed line, it is right as often as it says; below it, it is too sure."))
            if task == api.CLASSIFICATION else (
                tr("Level of the quantile"), tr("Share of the values below it"),
                tr("On the dashed line, its intervals are as wide as they should be.")),
            STEPS: (tr("Steps ahead"), metric_title("mase"), tr("The lower, the better.")),
            CUTS: (tr("Series") if task == api.FORECAST else tr("Cut"),
                   metric_title(self.outcome.main), "")}[kind]
        for side, title in zip(("bottom", "left"), titles):
            self.chart.getPlotItem().setLabel(side, title)
        parts = ["<span style='color:%s'>●</span> %s" % (c, esc(n)) for n, c in lines]
        if missing:
            parts.append(esc(tr("Without intervals: {}.").format(", ".join(missing))))
        self.legend.setText("&nbsp;&nbsp; ".join(parts) + (
            "<br><span style='color:%s'>%s</span>" % (GREY, esc(titles[2])) if titles[2] else ""))

    def _curve(self, kind, r):
        if kind == CUTS:
            y = r.each[self.outcome.main]
            return np.arange(1, len(y) + 1)[np.isfinite(y)], y[np.isfinite(y)]
        if kind == STEPS:
            y = self.run.by_step(r.who.key)
            return np.arange(1, len(y) + 1)[np.isfinite(y)], y[np.isfinite(y)]
        if self.outcome.task != api.CLASSIFICATION:
            return self.run.intervals(r.who.key)
        sure, right, rows = self.run.reliability(r.who.key)
        return sure[rows > 0], right[rows > 0]

    # - guardar y repetir -
    @property
    def picked(self):
        """El modelo del que se habla en «Evaluaciones guardadas»."""
        i = self.which_combo.currentIndex()
        refs = self.refs
        return refs[i] if 0 <= i < len(refs) else refs[0]

    def _show_saved(self):
        refs, before = self.refs, self.which_combo.currentData()
        with QSignalBlocker(self.which_combo):
            self.which_combo.clear()
            for r in refs:
                self.which_combo.addItem(r.name, r.version)
            self.which_combo.setCurrentIndex(max(self.which_combo.findData(before), 0))
        self.which_combo.setVisible(len(refs) > 1)
        ref, m = self.picked, None
        try:
            m = models().store.get(ref.version)
        except api.StoreError:
            pass
        reports = evaluations.read(m) if m is not None else []
        why = self._why_not_save(ref)
        idle = self.task is None
        self.save_button.setEnabled(m is not None and idle and why is None)
        self.valid_button.setVisible(m is not None and m["kind"] == api.OWN
                                     and m["state"] == api.DRAFT and evaluations.measured(m))
        self.repeat_button.setVisible(any(r.repeatable for r in reports))
        self.repeat_button.setEnabled(idle and self.data is not None)
        notes = [] if why is None or m is None else [esc(why)]
        last = evaluations.latest(m) if m is not None else None
        if not self.valid_button.isHidden() and not last.sure:
            notes.append(esc(tr("Its last evaluation does not show that it improves on the best "
                                "reference: it can be validated, but it will be shown like that.")))
        self.why_note.setText("<br>".join(notes))
        self.why_note.setVisible(bool(notes))
        parts = [report_html(r) for r in reversed(reports[-20:])] or [
            esc(tr("It has no saved evaluations yet."))]
        if self.repeated is not None and self.repeated[0] == ref.version:
            parts.insert(0, repeat_html(self.repeated[1]))
        show(self.saved_note, "<br><br>".join(parts))

    def _why_not_save(self, ref):
        """Por qué no se puede guardar, o ``None``."""
        if self.outcome is None:
            return tr("There is nothing to save yet: evaluate it first.")
        if ref.version in self.run.failures:
            return tr("It has failed: there is nothing to save.")
        if not self.run.complete:
            return tr("Only a finished evaluation can be saved.")
        row = self.outcome.row(ref.version)
        if row is not None and not row.fair:
            return tr("It cannot be saved: the model may already know these rows. Use the Held-out "
                      "Data of Model Trainer.")
        if self.outcome.against(ref.version) is None:
            return tr("No reference could be calculated: there is nothing to compare it with.")
        if (ref.version, self.outcome.main) in self.saved_as:
            return tr("This evaluation is already saved.")
        return None

    def save(self):
        ref = self.picked
        try:
            models().store.add_metrics(ref.version, self.run.report(ref.version, self.outcome.main))
        except (api.LocalizedError, OSError) as e:
            self.problem(e)
            return
        self.saved_as.add((ref.version, self.outcome.main))
        bus.changed.emit()

    def validate(self):
        try:
            models().store.set_state(self.picked.version, api.VALIDATED)
        except (api.LocalizedError, OSError) as e:
            self.problem(e)
        bus.changed.emit()

    def repeat(self):
        """Vuelve a calcular la última evaluación guardada que se pueda, con los datos conectados."""
        if self.task is not None or self.data is None:
            return
        ref = self.picked
        try:
            found = [r for r in evaluations.read(models().store.get(ref.version)) if r.repeatable]
        except api.StoreError as e:
            self.problem(e)
            return
        if not found:
            return
        self.repeated, self.job = None, "repeated"
        self.repeating = ref.version
        self.launch(_repeat, found[-1], ref, self.data)
        self.show_all()

    def onDeleteWidget(self):
        bus.changed.disconnect(self._store_changed)
        self.model_box.shutdown()
        super().onDeleteWidget()

    def send_report(self):
        if self.outcome is None or not self.outcome.done:
            self.report_caption(tr("There are no results yet."))
            return
        p = self.run.plan
        s, how = p.setup, []
        if p.kind == api.SERIES:
            how += [(tr("Series"), p.size), (tr("Steps ahead"), s.horizon), (tr("Origins"), s.origins)]
        else:
            how += [(tr("Rows"), p.size), (tr("Parts"), s.folds), (tr("Repetitions"), s.repeats),
                    (tr("Seed"), s.seed)] + ([(tr("Keep together"), s.group)] if s.group else [])
        self.report_items(tr("How it was measured"), how)
        self.report_paragraph(tr("Conclusion"), conclusion(self.outcome)[0])
        self.report_raw("<br><br>".join(self.result_lines()))
        if self.chart.isVisibleTo(self):
            self.report_plot(self.chart_combo.currentText(), self.chart.getPlotItem())


if __name__ == "__main__":
    WidgetPreview(OWFoundationEvaluation).run(set_data=Table("heart_disease"))
