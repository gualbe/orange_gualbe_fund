# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Foundation Forecaster: pronosticar series con un modelo fundacional, con su incertidumbre."""
import re

import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import QSize, Qt
from AnyQt.QtGui import QColor, QPalette
from AnyQt.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFormLayout, QHBoxLayout,
                             QLabel, QListWidget, QListWidgetItem, QPushButton, QSizePolicy,
                             QSpinBox)

from Orange.data import Table
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Output

from .. import api, forecaster, series, trial
from ..i18n import get_language, msg_text, tr
from ..runtime import models
from ._base import FundWidget, progress_of
from ._common import (BLUE, GREY, ORANGE, Note, NoteArea, NumberAxis, boolean, esc, number,
                      one_of, percent, plot, sanitize_settings)
from ._model import ModelBox
from ._shared import bus
from ._trialview import as_html

LEVELS = (50, 80, 90, 95)
MAX_HORIZON = 1000


def _names(value):
    """``None`` (lo que convenga) o una lista de nombres de columna."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        return list(value)
    raise ValueError(value)


def _name(value):
    if value is None or isinstance(value, str):
        return value
    raise ValueError(value)


def _work(ref, data, future, targets, time, group, covariates, horizon, confidence, device, test,
          state):
    """Lee las series, las pronostica y, si se pide, comprueba el modelo con su final."""
    stop = state.is_interruption_requested
    many = series.read(data, targets, time, group, covariates)
    known, notes = forecaster.known_future(data, many, future, horizon, covariates, group)
    found = forecaster.forecast(ref, many, horizon, confidence, known, device,
                                progress_of(state, 0, 50. if test else 100.), stop)
    found.notes = many.notes + notes + found.notes
    table = forecaster.as_table(found, data, group)
    ahead = sorted({k for f in known for k in f})
    state.set_partial_result((found, table, ahead))
    if not test:
        return None
    try:
        return trial.forecast(ref, many, horizon, device, progress=progress_of(state, 50., 100.),
                              should_stop=stop, confidence=confidence)
    except api.ModelError as e:                 # muy corta para esconder nada: hay pronóstico
        return e


_SPANISH = dict(zip(
    "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec Mon Tue Wed Thu Fri Sat Sun".split(),
    "ene feb mar abr may jun jul ago sep oct nov dic lun mar mié jue vie sáb dom".split()))
_NAMES = re.compile(r"\b(%s)\b" % "|".join(_SPANISH))


class DateAxis(pg.DateAxisItem):
    """Eje de fechas en hora universal, que es como las guarda Orange; o de números."""

    def __init__(self, orientation):
        super().__init__(orientation, utcOffset=0)
        self.dates = True

    def tickValues(self, low, high, size):
        return super().tickValues(low, high, size) if self.dates else \
            pg.AxisItem.tickValues(self, low, high, size)

    def tickStrings(self, values, scale, spacing):
        if not self.dates:
            return NumberAxis.tickStrings(self, values, scale, spacing)
        out = super().tickStrings(values, scale, spacing)
        return [_NAMES.sub(lambda m: _SPANISH[m[0]], t) for t in out] \
            if get_language() == "es" else out


class ColumnList(QListWidget):
    """Lista de columnas con casillas, que ocupa lo justo."""

    def __init__(self, changed):
        super().__init__()
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.itemChanged.connect(lambda _: changed())

    def fill(self, variables, chosen):
        self.blockSignals(True)
        self.clear()
        for v in variables:
            item = QListWidgetItem(gui.attributeIconDict[v], v.name)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if v.name in chosen
                               else Qt.CheckState.Unchecked)
            self.addItem(item)
        self.blockSignals(False)
        row = self.sizeHintForRow(0) if variables else 18
        self.setFixedHeight(min(max(len(variables), 1), 5) * row + 2 * self.frameWidth() + 2)

    def chosen(self):
        items = (self.item(i) for i in range(self.count()))
        return [i.text() for i in items if i.checkState() == Qt.CheckState.Checked]


class OWFoundationForecaster(FundWidget):
    name = "Foundation Forecaster"
    description = "Forecast time series with a pretrained model, with their uncertainty."
    icon = "icons/foundationforecaster.svg"
    priority = 30
    keywords = ["foundation", "chronos", "timesfm", "forecast", "time series", "pronostico",
                "series temporales", "prediccion"]

    class Inputs:
        data = Input("Time series", Table, default=True)
        future = Input("Future covariates", Table)
        model = Input("Foundation Model", api.ModelRef)

    class Outputs:
        forecast = Output("Forecast", Table)
        model = Output("Time series model", forecaster.SeriesModel, dynamic=False)

    saved_model = Setting(None)                     # referencia, sin rutas ni pesos
    targets = Setting(None, schema_only=True)       # None: lo que convenga
    group = Setting(None, schema_only=True)         # None: lo que convenga; "": ninguna
    covariates = Setting(None, schema_only=True)
    horizon = Setting(12)
    confidence = Setting(80)
    device = Setting("auto")
    test = Setting(True)

    def __init__(self):
        super().__init__()
        sanitize_settings(self, {
            "targets": _names, "group": _name, "covariates": _names, "test": boolean,
            "horizon": number(1, MAX_HORIZON, int), "confidence": one_of(LEVELS),
            "device": one_of(("auto", "cpu", "gpu"))})
        self.data = self.future = self.given = None
        self.found = self.outcome = self.was_ready = None
        self.ahead, self.shown = [], 0

        box = self.tbox(self.controlArea, "Model")
        self.model_box = ModelBox([api.SERIES], self.saved_model)
        self.model_box.changed.connect(self._other_model)
        box.layout().addWidget(self.model_box)

        box = self.tbox(self.controlArea, "Series")
        self.target_label, self.covariate_label = QLabel(), QLabel()
        self.bind(self.target_label.setText, "Columns to forecast")
        self.bind(self.covariate_label.setText, "Covariates")
        self.target_list = ColumnList(self._other_targets)
        self.covariate_list = ColumnList(self._other_covariates)
        self.bind(self.covariate_list.setToolTip, "Columns that help to forecast. If the future "
                                                  "ones are known, give them in Future covariates.")
        self.group_label, self.group_combo = QLabel(), QComboBox()
        self.bind(self.group_label.setText, "One series for each:")
        self.group_combo.activated.connect(self._other_group)
        self.time_note = Note()
        for w in (self.time_note, self.target_label, self.target_list, self.group_label,
                  self.group_combo, self.covariate_label, self.covariate_list):
            box.layout().addWidget(w)

        box = self.tbox(self.controlArea, "Forecast")
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        box.layout().addLayout(form)
        self.horizon_spin = QSpinBox()
        self.horizon_spin.setRange(1, MAX_HORIZON)
        self.horizon_spin.setValue(self.horizon)
        self.horizon_spin.setKeyboardTracking(False)
        self.horizon_spin.valueChanged.connect(self._other_horizon)
        self.level_combo = self.tchoice(
            "confidence", [(n, lambda n=n: percent(n / 100, 0)) for n in LEVELS], self.restart)
        self.device_combo = self.tchoice("device", [
            ("auto", "The fastest"), ("gpu", "Graphics card"), ("cpu", "Processor")], self.restart)
        for key, w in (("Steps ahead:", self.horizon_spin), ("Interval:", self.level_combo),
                       ("Run on:", self.device_combo)):
            label = QLabel()
            self.bind(label.setText, key)
            form.addRow(label, w)
        self.test_check = QCheckBox()
        self.test_check.setChecked(self.test)
        self.bind(self.test_check.setText, "Try it with the end of the series")
        self.bind(self.test_check.setToolTip, "Hides the last steps, forecasts them and compares "
                                              "them with what happened.")
        self.test_check.toggled.connect(self._test_set)
        box.layout().addWidget(self.test_check)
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

        self.series_label, self.series_combo = QLabel(), QComboBox()
        self.bind(self.series_label.setText, "Series:")
        self.series_combo.activated.connect(self._other_series)
        row = QHBoxLayout()
        row.addWidget(self.series_label)
        row.addWidget(self.series_combo, 1)
        self.mainArea.layout().addLayout(row)
        self.legend = Note()
        self.mainArea.layout().addWidget(self.legend)
        self.axis = DateAxis("bottom")
        self.chart = plot(bottom=self.axis, mouse=True)
        self.chart.setMinimumHeight(140)
        self.chart.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
        self.mainArea.layout().addWidget(self.chart, 1)
        self.note = Note()
        self.mainArea.layout().addWidget(NoteArea(self.note))
        bus.changed.connect(self._store_changed)
        self.i18n_init("foundationforecaster")
        self.busy(False)
        self._show_columns()
        self.retranslate_dynamic()
        self.restart()

    def sizeHint(self):
        return QSize(1000, 680)

    # - entradas -
    @Inputs.data
    def set_data(self, data):
        self.data = data

    @Inputs.future
    def set_future(self, data):
        self.future = data

    @Inputs.model
    def set_model(self, ref):
        self.given = ref

    def handleNewSignals(self):
        self.model_box.blockSignals(True)          # se empieza una vez, con todo puesto
        self.model_box.connect_model(self.given)
        self.model_box.blockSignals(False)
        self._show_columns()
        self.restart()

    # - qué columnas -
    def _choice(self):
        """``(tiempo, objetivos, grupo, covariables)`` con estos datos: lo elegido que siga
        existiendo o, si no hay nada, lo que convenga."""
        data = self.data
        if data is None:
            return None, [], None, []
        time = series.time_variable(data)
        possible = series.numeric(data.domain)
        targets = [v for v in possible if v.name in (self.targets or ())]
        if not targets and self.targets != []:          # [] es que las ha quitado todas
            targets = possible[:1]
        columns = forecaster.groups(data)
        group = next((v for v in columns if v.name == self.group), None)
        if group is None and self.group != "":
            group = forecaster.guess_group(data, time)
        out = {time, group, *targets}
        rest = [v for v in series.numeric(data.domain) + [c for c in columns if c.is_discrete]
                if v not in out]
        if self.covariates is not None:
            covariates = [v for v in rest if v.name in self.covariates]
        elif self.future is not None:              # si las dan, es para usarlas
            names = {v.name for v in self.future.domain.variables + self.future.domain.metas}
            covariates = [v for v in rest if v.name in names]
        else:
            covariates = []
        return time, targets, group, covariates

    def _show_columns(self):
        time, targets, group, covariates = self._choice()
        data, there = self.data, self.data is not None
        self.target_list.fill(series.numeric(data.domain) if there else [],
                              [v.name for v in targets])
        columns = forecaster.groups(data) if there else []
        self.covariate_list.fill(
            [v for v in series.numeric(data.domain) + [c for c in columns if c.is_discrete]
             if v not in (*targets, group)] if there else [], [v.name for v in covariates])
        self.group_combo.clear()
        self.group_combo.addItem(tr("(only one)"), "")
        for v in columns:
            self.group_combo.addItem(gui.attributeIconDict[v], v.name, v.name)
        self.group_combo.setCurrentIndex(
            max(self.group_combo.findData(group.name), 0) if group is not None else 0)
        for w in (self.group_combo, self.group_label):
            w.setVisible(bool(columns))
        for w in (self.covariate_list, self.covariate_label):
            w.setVisible(self.covariate_list.count() > 0)
        for w in (self.target_list, self.target_label):
            w.setVisible(there)
        self.time_note.setText("" if not there else tr("Time: {}").format(
            "<b>%s</b>" % esc(time.name)) if time is not None else
            tr("Without a column of time: one step per row."))
        self.time_note.setVisible(there)

    def _other_model(self):
        self.saved_model = self.model_box.saved
        self.restart()

    def _other_targets(self):
        self.targets = self.target_list.chosen()
        self._later(self._columns_changed)         # la lista no se rehace desde su propia señal

    def _other_covariates(self):
        self.covariates = self.covariate_list.chosen()
        self._later(self._columns_changed)

    def _other_group(self, i):
        self.group = self.group_combo.itemData(i)
        self._columns_changed()

    def _columns_changed(self):
        self._show_columns()
        self.restart()

    def _other_horizon(self, value):
        self.horizon = value
        self.restart()

    def _test_set(self, on):
        self.test = on
        self.restart()

    def _other_series(self, i):
        self.shown = i
        self._draw()

    def _store_changed(self):
        if self.model_box.ready != self.was_ready:
            self.restart()

    # - calcular -
    def restart(self):
        self.halt()
        self.clear_notes()
        self.found = self.outcome = None
        self.ahead = []
        ref, self.was_ready = self.model_box.ref, self.model_box.ready
        time, targets, group, covariates = self._choice()
        self.Outputs.forecast.send(None)
        usable = self.was_ready and ref.data == api.SERIES
        self.Outputs.model.send(forecaster.SeriesModel(
            ref, self.device, [v.name for v in covariates]) if usable else None)
        if ref.data != api.SERIES:
            self.problem(api.ModelError("{} is not a model for time series.", ref.name))
        elif self.data is not None:
            if not series.numeric(self.data.domain):
                self.problem(api.ModelError("The data has no numeric column to forecast."))
            elif not targets:
                self.problem(api.ModelError("Choose at least one column to forecast."))
            else:
                limit = self._limits(ref).get("max_horizon")
                if limit and self.horizon > limit:
                    self.show_msg(self.Warning.note, "This model works best with horizons of up to "
                                  "{} steps, and {} are asked for.", limit, self.horizon)
                if usable:
                    self.launch(_work, ref, self.data, self.future, targets, time, group,
                                covariates, self.horizon, self.confidence, self.device, self.test)
        self.show_result()

    @staticmethod
    def _limits(ref):
        entry = next((e for e in models().catalog if e.version_id == ref.version), None)
        return entry.limits if entry is not None else trial.models_limits(ref)

    def stop(self):
        self.halt()
        self.show_result()

    def busy(self, value):
        self.stop_button.setVisible(value)
        self.go_button.setVisible(not value)
        self.go_button.setEnabled(self.data is not None and self.model_box.ready)

    def on_partial_result(self, result):
        before = self.shown
        self.found, table, self.ahead = result
        self.shown = before if before < len(self.found.many.series) else 0
        self.Outputs.forecast.send(table)
        self.show_result()

    def completed(self, result):
        self.outcome = result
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
        self._show_columns()
        self.show_result()

    def show_result(self):
        found = self.found
        many = found.many.series if found is not None else []
        self.series_combo.clear()
        self.series_combo.addItems([s.name for s in many])
        self.series_combo.setCurrentIndex(self.shown if self.shown < len(many) else 0)
        for w in (self.series_combo, self.series_label):
            w.setVisible(len(many) > 1)
        if found is None:
            text = ""
            if self.task is not None:
                text = tr("Computing…")
            elif not self.model_box.ready:
                text = tr("The model is not ready yet: see the panel on the left.")
            elif self.data is None:
                text = tr("Connect a series to forecast it.")
            self.note.setText(text)
        else:
            lines = []
            if isinstance(self.outcome, Exception):
                lines.append("<span style='color:%s'>%s</span>" % (GREY, esc(msg_text(self.outcome))))
            elif self.outcome is not None:
                lines.append(as_html(self.outcome, 220))
            if self.ahead:
                lines.append(esc(tr("Covariates known ahead: {}").format(", ".join(self.ahead))))
            if any(s.step.kind == "workdays" for s in many):
                lines.append(esc(tr("Monday to Friday only: weekends are not forecast.")))
            told = set(self.outcome.warnings) if isinstance(self.outcome, trial.Trial) else set()
            lines += ["<span style='color:%s'>%s</span>" % (ORANGE, esc(msg_text(n)))
                      for n in found.notes if n not in told]
            self.note.setText("<br>".join(lines))
        self._draw()

    def _band(self, x, low, high, color, alpha):
        fill = QColor(color)
        fill.setAlpha(alpha)
        a, b = (pg.PlotCurveItem(x, v, pen=pg.mkPen(None)) for v in (low, high))
        self.chart.addItem(a)
        self.chart.addItem(b)
        self.chart.addItem(pg.FillBetweenItem(a, b, brush=fill))

    def _draw(self):
        """Lo conocido, el abanico y, si se ha probado, lo que habría pronosticado del final."""
        self.chart.clear()
        self.legend.setVisible(self.found is not None)
        self.chart.setVisible(self.found is not None)
        if self.found is None:
            return
        f, i = self.found, min(self.shown, len(self.found.many.series) - 1)
        s, time = f.many.series[i], f.many.time
        self.axis.dates = time is not None and bool(getattr(time, "have_date", True))
        ink = self.chart.palette().color(QPalette.ColorRole.Text)
        lonely = len(s.values) < 3 or np.isnan(s.values).mean() > .3
        self.chart.plot(s.times, s.values, connect="finite", pen=pg.mkPen(ink, width=1.3),
                        **(dict(symbol="o", symbolSize=4, symbolBrush=ink, symbolPen=None)
                           if lonely else {}))
        # se enlaza con el último valor conocido, sin que cuente como pronóstico
        join = lambda v: np.r_[s.values[-1], v]
        x = np.r_[s.times[-1], f.times[i]]
        self._band(x, join(f.low[i]), join(f.high[i]), BLUE, 60)
        if f.confidence > 50:
            self._band(x, join(f.inner[0][i]), join(f.inner[1][i]), BLUE, 90)
        self.chart.plot(x, join(f.point[i]), pen=pg.mkPen(BLUE, width=2.2),
                        **(dict(symbol="o", symbolSize=5, symbolBrush=BLUE, symbolPen=None)
                           if len(x) < 20 else {}))
        keys = [(ink.name(), tr("Known")), (BLUE, tr("Forecast"))]
        detail = self.outcome.detail.get(s.name) if isinstance(self.outcome, trial.Trial) else None
        tops, lows = [f.high[i]], [f.low[i]]
        if detail is not None:
            t, one, low, high = detail
            self._band(t, low, high, ORANGE, 45)
            self.chart.plot(t, one, pen=pg.mkPen(ORANGE, width=1.8,
                                                 style=Qt.PenStyle.DashLine))
            keys.append((ORANGE, tr("Test: hidden end")))
            tops.append(high)
            lows.append(low)
        self.legend.setText(" &nbsp; ".join("<span style='color:%s'>━</span> %s" % (c, esc(t))
                                            for c, t in keys) + " &nbsp; <span style='color:%s'>%s"
                            "</span>" % (GREY, esc(tr("Interval of {}, with that of 50% inside")
                                                   .format(percent(f.confidence / 100, 0)))))
        # lo de cerca: el pronóstico y unas cuantas veces su largura de historia
        h = len(f.point[i])
        first = max(0, len(s.times) - max(5 * h, 60))
        seen = np.concatenate([s.values[first:]] + tops + lows)
        seen = seen[np.isfinite(seen)]
        pad = (seen.max() - seen.min()) * .06 or 1.
        self.chart.setXRange(s.times[first], f.times[i][-1], padding=.02)
        self.chart.setYRange(seen.min() - pad, seen.max() + pad, padding=0)
        self.chart.setLabel("left", s.target)

    def send_report(self):
        ref = self.model_box.ref
        self.report_items(((tr("Model"), ref.name), (tr("Licence"), ref.licence)))
        if self.found is not None:
            self.report_plot(self.chart)
        if isinstance(self.outcome, trial.Trial):
            self.report_name(tr("Tried with your data"))
            self.report_raw(as_html(self.outcome))


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWFoundationForecaster).run()
