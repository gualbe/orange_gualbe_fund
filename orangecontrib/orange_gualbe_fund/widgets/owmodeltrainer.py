# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Model Trainer: ajustar un modelo descargado, o entrenar uno propio, con los datos del usuario."""
import threading
from datetime import datetime, timezone

import numpy as np
from AnyQt.QtCore import QSignalBlocker, QSize, Qt, QTimer
from AnyQt.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLabel,
                             QLineEdit, QMessageBox, QPushButton, QRadioButton, QScrollArea,
                             QSizePolicy, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from Orange.data import ContinuousVariable, Domain, Table
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Output

from .. import api, fitting, forecaster, images, series, trial
from ..core import design as designs, evaluations, recipe as recipes
from ..core.cancel import Cancelled
from ..i18n import msg_text, say, tr
from ..runtime import models
from ._base import FundWidget, progress_of
from ._common import (GREEN, GREY, ORANGE, RED, Bar, Column, Note, NoteArea, RowsTable, SideArea,
                      boolean, esc, num, number, one_of, plot, sanitize_settings, size, text)
from ._evaluationview import day, report_html, show
from ._model import ModelBox
from ._ready import ReadyBox
from ._shared import DATA_LABELS, TASK_LABELS, bus
from ._trainingview import MODE_LABELS, draw, facts, progress_text, result_html
from .owfoundationforecaster import MAX_HORIZON, ColumnList, _name, _names

TRAINING, RESULT, PENDING = range(3)
FIRST = {api.SERIES: "chronos-2-small"}            # Chronos-3 no se puede ajustar
SIZE_LABELS = {"mini": "Mini", "small": "Small", "medium": "Medium"}
NUMBERS = [k for k in recipes.NAMES]


def _prepare(design, data, setup, validation, state):
    made = fitting.Fitting.make(design, data, setup, validation, progress_of(state),
                                state.is_interruption_requested)
    return "prepared", made, made.problem(), made.existing(), made.paused()


def _train(made, finish, pause, state):
    """Entrena (o sigue) y mide el resultado con lo apartado. ``pause`` guarda antes de parar."""
    stop = lambda: pause.is_set() or state.is_interruption_requested()
    trained = made.run(progress_of(state, 0., 90.),
                       lambda d: state.set_partial_result(("live", d)), stop, finish)
    state.set_partial_result(("trained", trained))
    result = None
    if trained.manifest is not None:
        result = made.measure(trained.manifest, progress_of(state, 90., 100.), stop)
        if result is not None and not evaluations.measured(models().store.get(
                trained.manifest["id"])):
            row = result.outcome().row(trained.manifest["id"])
            if row is not None and row.metrics and result.outcome().best is not None:
                models().store.add_metrics(trained.manifest["id"], result.report())
    return "trained", trained, result


class OWModelTrainer(FundWidget):
    name = "Model Trainer"
    description = "Adjust a pretrained model, or train your own, with your data."
    icon = "icons/modeltrainer.svg"
    priority = 45
    keywords = ["foundation", "fine-tuning", "train", "lora", "adjust", "finetune", "entrenar",
                "ajustar", "aprender"]

    class Inputs:
        data = Input("Data", Table, default=True)
        validation = Input("Validation Data", Table)
        model = Input("Foundation Model", api.ModelRef)
        design = Input("Model Design", api.Design)

    class Outputs:
        model = Output("Foundation Model", api.ModelRef)
        held_out = Output("Held-out Data", Table)
        history = Output("Training History", Table)

    saved_model = Setting(None)                     # referencia, sin rutas ni pesos
    saved_design = Setting(None)                    # el de un entrenamiento que se retoma
    mode = Setting(api.LORA)
    arch = Setting("table/classification")
    size_name = Setting("mini")
    apart = Setting(20)                             # en %
    seed = Setting(0)
    horizon = Setting(12)
    device = Setting("auto")
    own_numbers = Setting(False)
    numbers = Setting({})                           # {"table/lora": {"steps": 120, …}}
    model_name = Setting("", schema_only=True)
    group = Setting("", schema_only=True)
    by = Setting(None, schema_only=True)            # series: None, la que convenga; "", ninguna
    targets = Setting(None, schema_only=True)       # None: lo que convenga
    image_column = Setting("", schema_only=True)

    def __init__(self):
        super().__init__()
        whole = lambda low, high: number(low, high, int)
        sanitize_settings(self, {
            "mode": one_of(api.MODES), "arch": one_of(ARCHS), "size_name": one_of(api.SIZES),
            "apart": whole(0, 50), "seed": whole(0, 9999), "horizon": whole(1, MAX_HORIZON),
            "device": one_of(("auto", "cpu", "gpu")), "own_numbers": boolean, "numbers": _numbers,
            "model_name": text, "group": text, "by": _name, "targets": _names,
            "image_column": text})
        self.data = self.validation = self.given = self.given_design = None
        self.kept = _design(self.saved_design)
        self.made = self.trouble = self.old = self.paused_job = None
        self.live = self.trained = self.result = self.wanted = None
        self.job, self.pause_flag, self.finishing = None, threading.Event(), False

        self.peek = QTimer(self)                    # lo que impide empezar puede acabarse solo
        self.peek.setInterval(1000)
        self.peek.timeout.connect(self._peek)
        self._build_model()
        self._build_data()
        self._build_numbers()
        gui.rubber(self.controlArea)
        self.time_note = Note()
        self.go_button, self.pause_button, self.finish_button = (
            self._button(k, c) for k, c in (("Train", self.train), ("Pause", self.pause),
                                            ("Finish now", self.finish)))
        self.bind(self.pause_button.setToolTip, "It saves its progress and can go on later, even if "
                  "you turn off the computer.")
        self.bind(self.finish_button.setToolTip, "It stops learning and keeps the best model so far.")
        row = QHBoxLayout()                         # arriba: con el panel lleno, abajo no se verían
        for b in (self.go_button, self.pause_button, self.finish_button):
            b.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            row.addWidget(b)
        row.addWidget(self.time_note, 1)
        row.addStretch()
        self.mainArea.layout().addLayout(row)
        self._build_views()
        bus.changed.connect(self._store_changed)
        self.i18n_init("modeltrainer")
        self.busy(False)
        self.handleNewSignals()

    def sizeHint(self):
        return QSize(1060, 720)

    # - piezas -
    def _build_model(self):
        box = self.tbox(self.controlArea, "What is trained")
        lay = box.layout()
        self.mode_group, self.mode_buttons = QButtonGroup(self), {}
        for mode, key, tip in (
                (api.LORA, MODE_LABELS[api.LORA], "It adds a few numbers to a downloaded model and "
                 "learns only those. The usual choice."),
                (api.LAST, MODE_LABELS[api.LAST], "It only changes the last layers of a downloaded "
                 "model. The fastest one, and the one that changes it least."),
                (api.SCRATCH, MODE_LABELS[api.SCRATCH], "A small model of your own that knows "
                 "nothing at first. To learn how they work, or for very particular data.")):
            b = self.mode_buttons[mode] = QRadioButton()
            self.bind(b.setText, key)
            self.bind(b.setToolTip, tip)
            self.mode_group.addButton(b)
            b.clicked.connect(lambda _, mode=mode: self._set("mode", mode))
            lay.addWidget(b)
        self.model_box = ModelBox([api.TABLE, api.IMAGE, api.SERIES], self.saved_model,
                                  lambda ref: api.cannot_tune(models(), ref) is None, FIRST)
        self.model_box.changed.connect(self._other_model)
        lay.addWidget(self.model_box)
        self.arch_combo, self.size_combo = QComboBox(), QComboBox()
        self.arch_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.arch_combo.setMinimumContentsLength(14)
        self.arch_combo.activated.connect(
            lambda i: self._set("arch", self.arch_combo.itemData(i)))
        self.size_combo.activated.connect(
            lambda i: self._set("size_name", self.size_combo.itemData(i)))
        self.own_row = QWidget()
        column = QVBoxLayout(self.own_row)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.arch_combo)
        column.addWidget(self.size_combo)
        lay.addWidget(self.own_row)
        self.design_note, self.other_button = Note(), self._button("Choose another", self._drop_design)
        lay.addWidget(self.design_note)
        lay.addWidget(self.other_button)
        self.need_box = ReadyBox()                  # motor, o modelo del que parte un diseño
        lay.addWidget(self.need_box)
        self.without_note = Note()
        lay.addWidget(self.without_note)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.name_edit, label = QLineEdit(self.model_name), QLabel()
        self.name_edit.setMaxLength(180)
        self.name_edit.editingFinished.connect(
            lambda: self._set("model_name", self.name_edit.text().strip()))
        self.bind(label.setText, "Name:")
        form.addRow(label, self.name_edit)
        lay.addLayout(form)

    def _build_data(self):
        self.data_box = self.tbox(self.controlArea, "The data")
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.data_box.layout().addLayout(form)
        self.group_combo, self.image_combo, self.by_combo = QComboBox(), QComboBox(), QComboBox()
        self.target_list = ColumnList(self._other_targets)
        for combo, attr in ((self.group_combo, "group"), (self.image_combo, "image_column"),
                            (self.by_combo, "by")):
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            combo.activated.connect(lambda i, combo=combo, attr=attr: self._set(
                attr, combo.itemData(i)))
        self.apart_spin = self._spin("apart", 0, 50)
        self.apart_spin.setSuffix(" %")
        self.device_combo = self.tchoice("device", [
            ("auto", "The fastest"), ("gpu", "Graphics card"), ("cpu", "Processor")], self.refresh)
        rows, every = (api.TABLE, api.IMAGE), (api.TABLE, api.IMAGE, api.SERIES)
        self.lines = []                             # (etiqueta, control, para qué datos)
        for key, w, kinds, tip in (
                ("Columns:", self.target_list, (api.SERIES,), ""),
                ("One for each:", self.by_combo, (api.SERIES,), ""),
                ("Steps ahead:", self._spin("horizon", 1, MAX_HORIZON), (api.SERIES,), ""),
                ("Set aside:", self.apart_spin, every,
                 "What the model never sees while training. It is used to measure it at the end, and "
                 "it comes out in Held-out Data."),
                ("Keep together:", self.group_combo, rows,
                 "Rows with the same value in this column (a patient, a shop…) always go in the "
                 "same part, and the column is not used to predict."),
                ("Images:", self.image_combo, (api.IMAGE,), ""),
                ("Seed:", self._spin("seed", 0, 9999), every,
                 "The same seed, with the same data and settings, trains the same model."),
                ("Run on:", self.device_combo, every, "")):
            label = QLabel()
            self.bind(label.setText, key)
            if tip:
                for x in (label, w):
                    self.bind(x.setToolTip, tip)
            form.addRow(label, w)
            self.lines.append((label, w, kinds))
        self.seed_spin, self.horizon_spin = (next(
            w for a, w, _ in self.lines if w.property("attr") == n) for n in ("seed", "horizon"))

    def _build_numbers(self):
        self.numbers_box = self.tbox(self.controlArea, "How it learns")
        self.own_check = QCheckBox()
        self.bind(self.own_check.setText, "Choose the numbers myself")
        self.own_check.setChecked(self.own_numbers)
        self.own_check.toggled.connect(self._own_set)
        self.numbers_box.layout().addWidget(self.own_check)
        form, self.fields = QFormLayout(), {}
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for key in NUMBERS:
            low, high, _ = recipes.LIMITS[key]
            if key == "rate":
                w = QLineEdit()
                w.editingFinished.connect(lambda: self._rate_typed(self.fields["rate"][1].text()))
            else:
                w = QSpinBox()
                w.setRange(low, high)
                w.setKeyboardTracking(False)
                w.valueChanged.connect(lambda v, key=key: self._number_set(key, v))
            label = QLabel()
            self.bind_fn(lambda label=label, key=key: label.setText(tr(recipes.NAMES[key]) + ":"))
            for x in (label, w):
                self.bind(x.setToolTip, TIPS[key])
            form.addRow(label, w)
            self.fields[key] = label, w
        self.numbers_box.layout().addLayout(form)

    def _build_views(self):
        self.tabs = QTabWidget()
        self.mainArea.layout().addWidget(self.tabs)
        page = QWidget()
        lay = QVBoxLayout(page)
        self.note = Note()
        self.note_area = NoteArea(self.note)
        lay.addWidget(self.note_area)
        self.chart = plot()
        self.chart.setMinimumHeight(140)
        self.chart_frame = self.chart.framed()
        self.chart_frame.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
        lay.addWidget(self.chart_frame, 1)
        lay.addStretch()                            # sin curva todavía, la nota queda arriba
        self.tabs.addTab(page, "")
        # solo la tabla se desplaza de lado: lo que se dice de ella se ajusta a lo que se ve
        self.verdict, self.result_note, self.remarks = Note(), Note(), Note()
        self.result_area = SideArea(self.result_note)
        page, scroll = QWidget(), QScrollArea()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 6, 14, 6)
        lay.setSpacing(16)
        for note, w in ((self.verdict, self.verdict), (self.result_note, self.result_area),
                        (self.remarks, self.remarks)):
            note.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
            lay.addWidget(w)
        lay.addStretch()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        for w in (scroll.viewport(), page):
            w.setAutoFillBackground(False)
        self.tabs.addTab(scroll, "")
        page = QWidget()
        lay = QVBoxLayout(page)
        self.pending_note = Note()
        lay.addWidget(self.pending_note)
        self.table = RowsTable([
            Column("Name", lambda j: str(j.info.get("name") or ""), tip=_about),
            Column("What", _what),
            Column("Progress", lambda j: j.step / max(j.steps, 1), lambda j: num(j.step, 0),
                   bar=lambda j: Bar(j.step / max(j.steps, 1)), width=150),
            Column("State", lambda j: _state(j)[0], color=lambda j: _state(j)[1]),
            Column("Last saved", lambda j: j.when, lambda j: _moment(j.when), right=False),
            Column("Size", lambda j: j.bytes, lambda j: size(j.bytes))],
            key=lambda j: j.key, multiple=False)
        self.table.changed.connect(self._show_pending_buttons)
        lay.addWidget(self.table, 1)
        self.use_button, self.remove_button = self._button(
            "Go back to its settings", self.use_settings), self._button("Delete…", self.remove)
        row = QHBoxLayout()
        for b in (self.use_button, self.remove_button):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.tabs.addTab(page, "")
        for i, key in enumerate(("Training", "Result")):
            self.bind(lambda t, i=i: self.tabs.setTabText(i, t), key)
        self.tabs.currentChanged.connect(lambda i: i == PENDING and self._show_pending())

    def _spin(self, attr, low, high):
        spin = QSpinBox()
        spin.setRange(low, high)
        spin.setValue(getattr(self, attr))
        spin.setKeyboardTracking(False)
        spin.setProperty("attr", attr)
        spin.valueChanged.connect(lambda v: self._set(attr, v))
        return spin

    def _button(self, key, call):
        b = QPushButton()
        b.setAutoDefault(False)
        self.bind(b.setText, key)
        b.clicked.connect(lambda: call())
        return b

    # - entradas -
    @Inputs.data
    def set_data(self, data):
        self.data = data

    @Inputs.validation
    def set_validation(self, data):
        self.validation = data

    @Inputs.model
    def set_model(self, ref):
        self.given = ref

    @Inputs.design
    def set_design(self, design):
        self.given_design = design

    def handleNewSignals(self):
        self.model_box.blockSignals(True)          # se mira todo una vez, al final
        if self.data is not None:
            likely = trial.kind_of(self.data)
            kinds = [likely] + [k for k in (api.TABLE, api.IMAGE, api.SERIES)
                                if k != likely and self._fits(k)]
            self.model_box.set_kind(kinds[0], kinds)
        else:
            kinds = [api.TABLE, api.SERIES]
        self.model_box.connect_model(self.given)
        self.model_box.blockSignals(False)
        archs = self._archs()
        if self.arch not in archs:
            self.arch = archs[0]
        self.refresh()

    def _fits(self, kind):
        d = self.data.domain
        if kind == api.SERIES:
            return bool(series.numeric(d))
        return d.class_var is not None and bool(
            d.attributes if kind == api.TABLE else images.columns(self.data))

    def _archs(self):
        """Los modelos propios que valen para los datos conectados, primero los más adecuados."""
        if self.data is None:
            return [a for a in ARCHS if a.split("/")[0] in ("table", "series")]
        likely, cv = trial.kind_of(self.data), self.data.domain.class_var
        task = api.REGRESSION if cv is not None and cv.is_continuous else api.CLASSIFICATION
        of = lambda a: designs.KINDS[a.split("/")[0]].data
        out = [a for a in ARCHS if (of(a) == likely or self._fits(of(a)))
               and (of(a) != api.TABLE or a.endswith(task))]
        return sorted(out, key=lambda a: of(a) != likely) or [ARCHS[0]]

    # - ajustes -
    def _set(self, attr, value):
        if getattr(self, attr) != value:
            setattr(self, attr, value)
            self.refresh()

    def _other_model(self):
        self.saved_model = self.model_box.saved
        self.refresh()

    def _other_targets(self):
        self.targets = self.target_list.chosen()
        self._later(self.refresh)

    def _drop_design(self):
        self.saved_design = self.kept = None
        self.refresh()

    @property
    def place(self):
        d = self.design()
        return "%s/%s" % (d.data, d.mode)

    def _own_set(self, on):
        self.own_numbers = on
        if on and self.place not in self.numbers and self.made is not None:
            self._keep_numbers(self.made.recipe)
        self.refresh()

    def _keep_numbers(self, recipe):
        shown = recipes.shown(self.design())
        self.numbers = {**self.numbers, self.place: {k: recipe[k] for k in shown if k in recipe}}

    def _number_set(self, key, value):
        mine = self.numbers.get(self.place, {})
        if self.own_numbers and mine.get(key) != value:
            self.numbers = {**self.numbers, self.place: {**mine, key: value}}
            self.refresh()

    def _rate_typed(self, typed):
        try:
            value = float(typed.replace(",", "."))
            recipes.check({"rate": value})
        except (ValueError, api.ModelError):
            self._show_numbers()                    # vuelve a lo que había
            return
        self._number_set("rate", value)

    def design(self):
        """Lo que se va a entrenar: el diseño conectado, el que se retoma o lo elegido aquí."""
        d = self.given_design or self.kept
        if d is None and self.mode == api.SCRATCH:
            kind, _, task = self.arch.partition("/")
            d = api.Design.new(kind, self.size_name, task, tr("My model"))
        elif d is None:
            ref = self.model_box.ref
            d = api.Design.tune(ref, self.mode, _rank(ref),
                                "%s %s" % (ref.name[:180], tr("(adjusted)")))
        return designs.replace(d, name=self.model_name) if self.model_name else d

    @property
    def kind(self):
        return self.design().data

    def _columns(self):
        """Series: ``(objetivos, tiempo, columna que las distingue)`` elegidos o por defecto."""
        time, possible = series.time_variable(self.data), series.numeric(self.data.domain)
        targets = [v for v in possible if v.name in (self.targets or ())]
        if not targets and self.targets != []:
            targets = possible[:1]
        by = next((v for v in forecaster.groups(self.data) if v.name == self.by), None)
        if by is None and self.by != "":
            by = forecaster.guess_group(self.data, time)
        return targets, time, by

    def setup(self):
        """Lo elegido, para los datos que hay."""
        own = tuple(sorted(self.numbers.get(self.place, {}).items())) if self.own_numbers else ()
        out = dict(apart=self.apart / 100, seed=self.seed, device=self.device, recipe=own,
                   horizon=self.horizon)
        if self.data is None:
            return fitting.Setup(**out)
        if self.kind == api.SERIES:
            targets, time, by = self._columns()
            return fitting.Setup(targets=tuple(v.name for v in targets),
                                 time=time.name if time is not None else "",
                                 by=by.name if by is not None else "", **out)
        names, image = {v.name for v in self.data.domain.attributes + self.data.domain.metas}, ""
        if self.kind == api.IMAGE:
            found = [v.name for v in images.columns(self.data)]
            image = self.image_column if self.image_column in found else (found or [""])[0]
        return fitting.Setup(group=self.group if self.group in names else "", image=image, **out)

    # - preparar -
    @property
    def needs(self):
        """La caja que dice qué falta: la del modelo elegido aquí, o la de un diseño."""
        d = self.given_design or self.kept
        return self.need_box if d is not None or self.mode == api.SCRATCH else self.model_box.box

    def refresh(self):
        """Con otros datos o ajustes: reparte las filas y mira si hay algo hecho con ellos."""
        self._leave()
        self.clear_notes()
        self.made = self.trouble = self.old = self.paused_job = None
        self.live = self.trained = self.result = None
        self._show_controls()
        self._send()
        if self.needs.ready and self.trouble is None:
            self.job = "prepare"
            self.launch(_prepare, self.design(), self.data, self.setup(), self.validation)
        self.was_ready = self.needs.ready
        self.show_all()

    def _leave(self):
        """Deja lo que estuviera haciendo. Un entrenamiento guarda antes de parar."""
        self.pause_flag.set()
        self.finishing = False
        self.halt()

    def _store_changed(self):
        """Se ha descargado o borrado un modelo, o ha cambiado un entrenamiento."""
        if self.job != "train" or self.task is None:
            self._show_model()
            gone = self.old is not None and not self._there(self.old["id"])
            if self.needs.ready != self.was_ready or gone:
                self.refresh()
                return
        self._show_pending()

    @staticmethod
    def _there(version):
        return any(m["id"] == version for m in models().store.versions())

    # - entrenar -
    @property
    def startable(self):
        return self.made is not None and self.trouble is None and self.task is None and (
            self.old is None or self.unmeasured) and not self.elsewhere

    @property
    def elsewhere(self):
        """Si este mismo entrenamiento está en marcha en otra ventana, o aún guardando en esta."""
        return self.paused_job is not None and self.paused_job.running

    def _peek(self):
        if self.task is None and self.made is not None and self.old is None:
            self._look_paused(False)
        elif self.task is None or self.job == "train":
            self.peek.stop()

    @property
    def unmeasured(self):
        """Entrenado y sin medir: se paró, o falló, justo al final."""
        return self.old is not None and self.result is None and self.made is not None \
            and self.made.counts()[2] > 0 and not evaluations.measured(self.old)

    def train(self, finish=False):
        """Empieza, o sigue donde se quedó."""
        if not self.startable:
            return
        self.clear_notes()
        self.job, self.pause_flag, self.finishing = "train", threading.Event(), finish
        self.launch(_train, self.made, finish, self.pause_flag)
        self.tabs.setCurrentIndex(TRAINING)
        self.show_all()

    def pause(self):
        """Pide parar: el motor guarda lo que lleva, y entonces termina la tarea."""
        if self.job == "train" and self.task is not None:
            self.pause_flag.set()
            self.show_all()

    def finish(self):
        """No aprender más y quedarse con lo mejor: es una pausa y volver solo para acabar."""
        if self.job == "train" and self.task is not None:
            self.finishing = True
            self.pause_flag.set()
        elif self.paused_job is not None:
            self.train(finish=True)
        self.show_all()

    def on_partial_result(self, result):
        kind, value = result
        if kind == "live":
            self.live = value
            self._show_curve()
            self._show_time()
            self._show_note()
        elif kind == "trained":
            self._take(value)
            bus.changed.emit()

    def _take(self, trained):
        self.trained, self.old = trained, trained.manifest
        self.paused_job = None
        self._send()
        self.show_all()

    def completed(self, result):
        if result[0] == "prepared":
            _, self.made, self.trouble, self.old, self.paused_job = result
            if self.paused_job is not None:
                self.live = _live(self.paused_job)
            elif self.wanted is not None:
                self.say(self.Warning.note, "The connected data is not that of the training you "
                         "chose: with this data it would be another one. The unfinished one is kept.")
            self.wanted = None
            if self.elsewhere or self.trouble is not None:
                self.peek.start()
        else:
            _, _, self.result = result
            if self.old is not None:
                self.old = models().store.get(self.old["id"])
            bus.changed.emit()
            if self.result is not None:
                self.tabs.setCurrentIndex(RESULT)
        self._send()
        self.show_all()

    def failed(self):
        self._look_paused()

    def on_exception(self, ex):
        super().on_exception(ex)
        if isinstance(ex, Cancelled) and self.job == "train":
            self._look_paused()
            if self.finishing:
                self.finishing = False
                self._later(lambda: self.train(finish=True))

    def problem(self, error):
        """Lo que impide entrenar con estos datos se dice en la ventana, no como un fallo."""
        if self.job == "prepare" and isinstance(error, api.LocalizedError):
            self.trouble = error
            self.show_all()
        else:
            super().problem(error)

    def _look_paused(self, tell=True):
        """Lo que hay guardado de este entrenamiento."""
        if self.made is not None:
            before = self.old
            self.paused_job, self.old = self.made.paused(), self.made.existing()
            self.live = _live(self.paused_job) or self.live
            if self.old is not None and before is None:
                self._send()
            self.trouble = self.made.problem()
        if self.elsewhere or self.trouble is not None:
            self.peek.start()
        else:
            self.peek.stop()
        if tell:
            bus.changed.emit()
        self.show_all()

    def busy(self, value):
        training = value and self.job == "train"
        for box in (self.data_box, self.numbers_box):
            box.setEnabled(not training)
        for w in (*self.mode_buttons.values(), self.model_box.combo, self.own_row,
                  self.other_button, self.name_edit):
            w.setEnabled(not training)
        self.go_button.setVisible(not training)
        self.pause_button.setVisible(training)
        if getattr(self, "tabs", None) is not None:
            self.use_button.setEnabled(not training)

    # - salidas -
    def _send(self):
        ref = None
        if self.old is not None:
            ref = api.ModelRef.of_manifest(self.old, models().catalog)
        self.Outputs.model.send(ref)
        self.Outputs.held_out.send(self.made.held_out() if self.made is not None else None)
        self.Outputs.history.send(self._history_table() if self.old is not None
                                  or self.trained is not None else None)

    @property
    def history(self):
        if self.trained is not None:
            return self.trained.history
        if self.old is not None:
            return (self.old.get("training") or {}).get("history") or []
        return self.live["history"] if self.live else []

    def _history_table(self):
        keys = ("step", "loss", "value", "seconds")
        x = [[np.nan if r.get(k) is None else r[k] for k in keys] for r in self.history]
        columns = [ContinuousVariable("Step", number_of_decimals=0),
                   ContinuousVariable("Learning error", number_of_decimals=5),
                   ContinuousVariable("Validation error", number_of_decimals=5),
                   ContinuousVariable("Seconds", number_of_decimals=1)]
        out = Table.from_numpy(Domain(columns), np.array(x, dtype=float).reshape(-1, 4))
        out.name = self.Outputs.history.name
        return out

    # - vistas -
    def retranslate_dynamic(self):
        self.model_box.retranslate()
        self.need_box.retranslate()
        self.table.retranslate()
        self._show_controls()
        self.show_all()

    def show_all(self):
        self._show_time()
        self._show_note()
        self._show_result()
        self._show_pending()
        self._show_numbers()
        self._show_curve()

    def _show_curve(self):
        self.chart_frame.setVisible(bool(self.history))
        draw(self.chart, self.history, *(
            (self.trained.best, None) if self.trained is not None else
            (self.old["training"]["best"], None) if self.old is not None and self.old["training"]
            else (self.live["best"], self.live["steps"]) if self.live else (None, None)))

    def _show_controls(self):
        self._show_model()
        self._show_columns()
        self._show_numbers()
        for spin, attr in ((self.apart_spin, "apart"), (self.seed_spin, "seed"),
                           (self.horizon_spin, "horizon")):
            with QSignalBlocker(spin):
                spin.setValue(getattr(self, attr))

    def _show_model(self):
        """Los controles de lo que se entrena: solo los que vienen al caso."""
        d = self.given_design or self.kept
        if self.given is not None and self.mode == api.SCRATCH and d is None:
            self.mode = api.LORA                    # un modelo conectado es para ajustarlo
        for mode, b in self.mode_buttons.items():
            b.setChecked(self.mode == mode)
            b.setVisible(d is None and (mode != api.SCRATCH or self.given is None))
        scratch = d is None and self.mode == api.SCRATCH
        self.model_box.setVisible(d is None and not scratch)
        self.own_row.setVisible(scratch)
        with QSignalBlocker(self.arch_combo), QSignalBlocker(self.size_combo):
            self.arch_combo.clear()
            for a in self._archs():
                kind, _, task = a.partition("/")
                self.arch_combo.addItem(tr(designs.KINDS[kind].name) + (
                    " · " + tr(TASK_LABELS[task]) if task and self.data is None else ""), a)
            self.arch_combo.setCurrentIndex(max(self.arch_combo.findData(self.arch), 0))
            self.size_combo.clear()
            for s in api.SIZES:
                self.size_combo.addItem(tr(SIZE_LABELS[s]), s)
            self.size_combo.setCurrentIndex(self.size_combo.findData(self.size_name))
        if d is not None:
            lines = ["<b>%s</b>" % esc(d.name), esc(tr(MODE_LABELS[d.mode]))]
            if d.base is not None:
                lines.append(esc(tr("Starts from {}").format(d.base.name)))
            else:
                lines.append(esc(tr("{} parameters").format(num(d.parameters, 0))))
            self.design_note.setText("<br>".join(lines))
        self.design_note.setVisible(d is not None)
        self.other_button.setVisible(self.given_design is None and self.kept is not None)
        if d is not None or scratch:
            self.need_box.look(d.base if d is not None else None)
        else:
            self.need_box.clear()
        ref = d.base if d is not None else None if scratch else self.model_box.ref
        found = api.cannot_tune(models(), ref) if ref is not None else None
        if self.needs.ready or self.given is not None or d is not None:
            self.trouble = found or self.trouble
        without = [(r.name, api.cannot_tune(models(), r)) for r in api.available(
            models(), self.model_box.kind)]
        without = [(n, w) for n, w in without if w is not None]
        self.without_note.setText("<span style='color:%s'>%s</span>" % (GREY, esc(
            tr("Not in the list, because they cannot be adjusted: {}.").format(
                ", ".join(n for n, _ in without)))))
        self.without_note.setToolTip("<p>%s</p>" % "</p><p>".join(esc(msg_text(w))
                                                                  for _, w in without))
        self.without_note.setVisible(bool(without) and d is None and not scratch
                                     and self.given is None)
        shown = self.design().name if not self.model_name else ""
        self.name_edit.setPlaceholderText(shown)
        if self.name_edit.text() != self.model_name:
            self.name_edit.setText(self.model_name)

    def _show_columns(self):
        there, data, kind = self.data is not None, self.data, self.kind
        shown = set()
        if there and kind == api.SERIES:
            targets, _, by = self._columns()
            columns = forecaster.groups(data)
            self.target_list.fill(series.numeric(data.domain), [v.name for v in targets])
            self._fill(self.by_combo, tr("(only one)"), columns, by.name if by is not None else "")
            shown = {self.target_list} | ({self.by_combo} if columns else set())
        elif there:
            columns = [v for v in data.domain.attributes + data.domain.metas
                       if (v.is_discrete or v.is_string or v.is_continuous)
                       and v not in images.columns(data)]
            self._fill(self.group_combo, tr("(nothing)"), columns, self.group)
            found = images.columns(data)
            self._fill(self.image_combo, None, found, self.image_column)
            shown = {self.group_combo} | ({self.image_combo} if len(found) > 1 else set())
        special = {self.target_list, self.by_combo, self.group_combo, self.image_combo}
        for label, w, kinds in self.lines:
            on = kind in kinds and (w not in special or w in shown) \
                and (there or w is not self.apart_spin)
            label.setVisible(on)
            w.setVisible(on)

    @staticmethod
    def _fill(combo, first, columns, name):
        with QSignalBlocker(combo):
            combo.clear()
            if first is not None:
                combo.addItem(first, "")
            for v in columns:
                combo.addItem(gui.attributeIconDict[v], v.name, v.name)
            combo.setCurrentIndex(max(combo.findData(name), 0))

    def _show_numbers(self):
        keys = recipes.shown(self.design())
        mine = self.numbers.get(self.place, {}) if self.own_numbers else {}
        recipe = {**(self.made.recipe if self.made is not None else {}), **mine}
        with QSignalBlocker(self.own_check):
            self.own_check.setChecked(self.own_numbers)
        for key, (label, w) in self.fields.items():
            there = key in keys and key in recipe
            for x in (label, w):
                x.setVisible(there)
            w.setEnabled(self.own_numbers)
            if there:
                with QSignalBlocker(w):
                    if key == "rate":
                        w.setText(("%.3g" % recipe[key]).replace(".", _comma()))
                    else:
                        w.setValue(recipe[key])

    def _show_time(self):
        """El botón dice qué va a hacer, y encima, por dónde va."""
        key, lines, live = "Train", [], self.live
        if self.task is not None and self.job == "train":
            if self.finishing:
                lines.append(tr("Finishing…"))
            elif self.pause_flag.is_set():
                lines.append(tr("Saving its progress…"))
            elif self.trained is not None:
                lines.append(tr("Measuring it with what was set aside…"))
            elif live:
                lines.append(progress_text(live))
        elif self.unmeasured:
            key = "Measure it"
        elif self.elsewhere:
            lines.append(tr("It is being trained in another window, at step {} of {}.").format(
                num(self.paused_job.step, 0), num(self.paused_job.steps, 0)))
        elif self.old is not None:
            lines.append(tr("Finished."))
        elif self.paused_job is not None:
            key = "Continue training"
            lines.append(tr("Paused at step {} of {}.").format(
                num(self.paused_job.step, 0), num(self.paused_job.steps, 0)))
        self.go_button.setText(tr(key))
        self.go_button.setEnabled(self.startable)
        learning = self.task is not None and self.job == "train" and self.trained is None
        self.pause_button.setEnabled(learning and not self.pause_flag.is_set())
        self.finish_button.setVisible(learning or self.task is None and self.paused_job is not None)
        self.finish_button.setEnabled((learning and not self.pause_flag.is_set() and bool(
            live and live["step"])) or (self.task is None and self.startable))
        self.time_note.setText(esc("\n".join(lines)))
        self.time_note.setVisible(bool(lines))

    def _show_note(self):
        orange = lambda t: "<span style='color:%s'>%s</span>" % (ORANGE, esc(t))
        lines, made = [], self.made
        if self.trouble is not None:
            lines.append("<span style='color:%s'>%s</span>" % (RED, esc(msg_text(self.trouble))))
        elif not self.needs.ready:
            lines.append(esc(tr("The model is not ready yet: see the panel on the left.")))
        elif made is None:
            lines.append(esc(tr("Dividing the data…")))
        if made is not None:
            learn, check, apart = made.counts()
            if made.data is not None and made.order.data:
                lines.append(esc(self._parts_text(learn, check, apart)))
                if self.kind == api.SERIES and self.validation is not None:
                    lines.append(orange(tr("Validation Data is not used with series: they are "
                                           "always checked with what comes next in time.")))
            if self.design().mode == api.SCRATCH:
                lines.append(esc(tr(
                    "A model trained from scratch here will not match the downloaded ones, which "
                    "learnt from millions of examples: use it to learn how they work, or with very "
                    "particular data.")))
            lines += [orange(msg_text(n)) for n in made.notes]
        if self.trained is not None:
            lines += [orange(msg_text(w)) for w in self.trained.warnings]
            if self.trained.manifest is None:
                lines.append("<b>%s</b>" % orange(tr(
                    "Training has not improved the model with the validation data, so no new "
                    "version is saved: use the original one.")))
        if self.old is not None:
            t = self.old["training"]
            lines.append("<b><span style='color:%s'>%s</span></b> %s" % (GREEN, esc(
                tr("Trained: {}.").format("%s v%d" % (self.old["name"], self.old["number"]))),
                esc(facts(t) if t else "")))
        elif self.paused_job is not None and self.task is None and not self.elsewhere:
            lines.append(esc(tr("Paused at step {} of {}, saved on {}. It goes on from there, with the "
                                "same result as without stopping.").format(
                num(self.paused_job.step, 0), num(self.paused_job.steps, 0),
                _moment(self.paused_job.when))))
        self.note.setText("<br>".join(lines))
        self.note_area.updateGeometry()

    def _parts_text(self, learn, check, apart):
        if self.kind == api.SERIES:
            key = "It learns from {} steps, decides when to stop with the next {} and sets aside the " \
                  "last {} to measure it."
        elif self.kind == api.IMAGE:
            key = "It learns from {} images, decides when to stop with {} and sets aside {} to " \
                  "measure it."
        else:
            key = "It learns from {} rows, decides when to stop with {} and sets aside {} to " \
                  "measure it."
        if not apart:
            return say("It learns from {} and decides when to stop with {}. Nothing is set aside, so "
                       "the new model will not be measured.", num(learn, 0), num(check, 0))
        return say(key, num(learn, 0), num(check, 0), num(apart, 0))

    def result_text(self):
        return "<br><br>".join(v for v in (self.verdict.text(), self.result_note.text(),
                                           self.remarks.text()) if v)

    def _show_result(self):
        verdict, figures, lines = "", "", []
        if self.result is not None:
            verdict, figures, *lines = result_html(self.result, self.design().mode == api.SCRATCH)
            lines += ["<span style='color:%s'>%s</span>" % (ORANGE, esc(msg_text(n)))
                      for n in self.result.outcome().notes]
        elif self.old is not None:
            reports = evaluations.read(self.old)
            figures = "<br><br>".join(report_html(r) for r in reversed(reports[-5:]))
        if self.old is not None and self.old["training"]:
            lines.append(esc(facts(self.old["training"])))
        if self.old is not None and (self.result is not None or figures or lines):
            lines.append("<span style='color:%s'>%s</span>" % (GREY, esc(tr(
                "The new version is a draft in Model Registry, with this measure saved."
                if evaluations.measured(self.old) else
                "The new version is a draft in Model Registry, without any measure yet."))))
        if not (verdict or figures or lines):
            lines = [esc(tr("When it finishes, here you will see the trained model next to the "
                            "original one and to simple references, measured with rows that none of "
                            "them has seen."))]
        self.verdict.setText(verdict)
        show(self.result_note, figures)
        self.remarks.setText("<br><br>".join(v for v in lines if v))
        self.verdict.setVisible(bool(verdict))
        self.result_area.setVisible(bool(figures))
        self.result_area.updateGeometry()

    def _jobs(self):
        return api.Trainings(models().store.root).all()

    def _show_pending(self):
        jobs = self._jobs()
        self.tabs.setTabText(PENDING, " ".join([tr("Unfinished")] + ["(" + num(len(jobs), 0) + ")"] * bool(jobs)))
        self.table.set_rows(jobs)
        self.pending_note.setText(esc(tr(
            "Paused trainings and those that were cut short. Each one goes on when the same data and "
            "settings come back.") if jobs else tr("There are no unfinished trainings.")))
        self.table.setVisible(bool(jobs))
        self._show_pending_buttons()

    def _show_pending_buttons(self):
        chosen = self.table.selected()
        training = self.task is not None and self.job == "train"
        self.use_button.setVisible(self.table.isVisibleTo(self.tabs.widget(PENDING)))
        self.remove_button.setVisible(self.use_button.isVisibleTo(self.tabs.widget(PENDING)))
        self.use_button.setEnabled(bool(chosen) and not training)
        self.remove_button.setEnabled(bool(chosen) and not chosen[0].running)

    # - entrenamientos sin acabar -
    def use_settings(self):
        """Pone el diseño y los ajustes de uno: si los datos son los mismos, se puede seguir."""
        job = next(iter(self.table.selected()), None)
        if job is None:
            return
        d, s = _design(job.info.get("design")), job.info.get("settings")
        if d is None or not isinstance(s, dict):
            self.say(self.Warning.note, "This training was saved by another version of the add-on: "
                     "it cannot go on here.")
            return
        if self.given_design is not None or self.given is not None:
            self.say(self.Warning.note, "Disconnect the model or the design from the input first: "
                     "it is what is being trained.")
            return
        self.saved_design, self.kept, self.model_name = d.to_dict(), d, ""
        for attr, key, check in (
                ("seed", "seed", number(0, 9999, int)), ("horizon", "horizon",
                                                         number(1, MAX_HORIZON, int)),
                ("group", "group", text), ("by", "by", text), ("image_column", "image", text),
                ("targets", "targets", _names), ("device", "device", one_of(("auto", "cpu", "gpu")))):
            try:
                setattr(self, attr, check(s[key]))
            except (KeyError, ValueError, TypeError):
                pass
        try:
            self.apart = number(0, 50, int)(round(100 * s["apart"]))
        except (KeyError, ValueError, TypeError):
            pass
        self.own_numbers = True
        self._keep_numbers(_numbers({"x": job.info.get("recipe") or {}}).get("x", {}))
        self.wanted = job.key
        with QSignalBlocker(self.device_combo):
            self.device_combo.setCurrentIndex(self.device_combo.findData(self.device))
        self.refresh()
        self.tabs.setCurrentIndex(TRAINING)

    def remove(self):
        job = next(iter(self.table.selected()), None)
        if job is None:
            return
        box = QMessageBox(QMessageBox.Icon.Warning, tr("Delete a training"), tr(
            "Delete «{}», at step {} of {}? Everything it has learnt is lost, and this cannot be "
            "undone.").format(job.info.get("name") or "", num(job.step, 0), num(job.steps, 0)),
            parent=self)
        yes = box.addButton(tr("Delete"), QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(box.addButton(tr("Cancel"), QMessageBox.ButtonRole.RejectRole))
        box.exec()
        if box.clickedButton() is yes:
            self.really_remove(job)

    def really_remove(self, job):
        try:
            api.Trainings(models().store.root).remove(job.key)
        except (api.LocalizedError, OSError) as e:
            super().problem(e)
        if self.paused_job is not None and self.paused_job.key == job.key:
            self.paused_job = self.live = None
        bus.changed.emit()
        self.show_all()

    def onDeleteWidget(self):
        self.pause_flag.set()                       # el entrenamiento guarda antes de cerrar
        self.peek.stop()
        bus.changed.disconnect(self._store_changed)
        self.model_box.shutdown()
        self.need_box.shutdown()
        super().onDeleteWidget()

    def send_report(self):
        d = self.design()
        items = [(tr("Model"), d.name), (tr("How it is trained"), tr(MODE_LABELS[d.mode]))]
        if d.base is not None:
            items.append((tr("Starts from"), d.base.name))
        self.report_items(items)
        if self.data is not None:
            self.report_data(tr("Data"), self.data)
        if self.made is not None:
            self.report_items(tr("How it learns"), [
                (tr(recipes.NAMES[k]), "%g" % self.made.recipe[k]) for k in recipes.shown(d)
                if k in self.made.recipe])
        self.report_raw(self.note.text())
        if self.history:
            self.report_plot(tr("Training"), self.chart.getPlotItem())
        if self.old is not None:
            self.report_name(tr("Result"))
            self.report_raw(self.result_text())


# -- lo guardado, comprobado ----------------------------------------------------------------------

ARCHS = tuple("%s/%s" % (k.key, t) if k.data == api.TABLE else k.key
              for k in designs.KINDS.values()
              for t in (k.tasks if k.data == api.TABLE else ("",)))
TIPS = {
    "steps": "How many times it corrects itself, at most.",
    "rate": "How much it changes at each step. Too high and it becomes unstable; too low and it "
            "hardly learns.",
    "batch": "How many examples it looks at in each step. More of them need more memory.",
    "rows": "How many rows it looks at in each step. More of them need more memory.",
    "context": "How many steps of the past of each series it looks at.",
    "every": "Every how many steps it is measured with the validation data.",
    "patience": "How many measures without improving it waits before stopping. 0: it never stops "
                "early."}


def _comma():
    from ..i18n import get_language
    return "," if get_language() == "es" else "."


def _numbers(value):
    """``{tipo/modo: {número: valor}}``, sin lo que no valga."""
    if not isinstance(value, dict):
        raise ValueError(value)
    out = {}
    for place, some in value.items():
        if isinstance(place, str) and isinstance(some, dict):
            out[place] = {}
            for k, v in some.items():
                try:
                    if k in recipes.NAMES:
                        out[place][k] = recipes.check({k: v})[k]
                except api.ModelError:
                    pass
    return out


def _design(value):
    try:
        return api.Design.from_dict(value) if value is not None else None
    except api.ModelError:
        return None


def _rank(ref):
    """El tamaño del ajuste: si se sigue con uno propio, el que ya tiene."""
    try:
        rank = models().store.get(ref.version)["recipe"].get("rank")
    except api.StoreError:
        rank = None
    return rank if rank in designs.RANKS else 8


def _live(job):
    """Lo que se enseña de un entrenamiento parado."""
    if job is None or not isinstance((job.point or {}).get("history"), list):
        return None
    return {"step": job.step, "steps": job.steps, "best": job.point.get("best"), "left": None,
            "history": job.point["history"], "seconds": job.seconds, "rate": None}


def _about(job):
    data, d = job.info.get("data") or {}, _design(job.info.get("design"))
    out = [str(job.info.get("name") or "")]
    if d is not None and d.base is not None:
        out.append(tr("Starts from {}").format(d.base.name))
    if type(data.get("rows")) is int:
        out.append(say("{} rows", num(data["rows"], 0)))
    if type(data.get("series")) is int:
        out.append(say("{} series", num(data["series"], 0)))
    return " · ".join(out)


def _what(job):
    d = _design(job.info.get("design"))
    return "" if d is None else "%s · %s" % (
        tr(DATA_LABELS[d.data]), "LoRA" if d.mode == api.LORA else tr(MODE_LABELS[d.mode]))


def _state(job):
    if job.running:
        return tr("Running") + (" (%s)" % job.who if job.who else ""), GREEN
    return tr("Paused"), None


def _moment(when):
    """Día y hora de aquí."""
    if not when:
        return ""
    at = datetime.fromtimestamp(when, timezone.utc)
    return "%s %s" % (day(at.isoformat()), at.astimezone().strftime("%H:%M"))


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWModelTrainer).run(set_data=Table("heart_disease"))
