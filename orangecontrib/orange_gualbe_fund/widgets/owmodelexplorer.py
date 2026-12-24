# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Model Explorer: ver, comparar, descargar y probar modelos preentrenados."""
from datetime import datetime

import numpy as np
from AnyQt.QtCore import QSize, Qt
from AnyQt.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                             QMessageBox, QPushButton, QScrollArea, QSplitter, QTabWidget,
                             QVBoxLayout, QWidget)

from Orange.data import (ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table,
                         TimeVariable)
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Output

from .. import api, trial
from ..core import safetensors
from ..i18n import LocalizedError, localized, msg_text, tr
from ..runtime import models
from ._anatomy import AnatomyView
from ._base import FundWidget, progress_of, readable
from ._cards import Card, CardList
from ._common import (GREY, ORANGE, RED, Column, LogAxis, Note, PointNames, RowsTable, boolean, dots,
                      esc, num, one_of, parameters, plot, sanitize_settings, size, text)
from ._ready import EngineBox, Job, ReadyBox
from ._shared import (AREA_LABELS, DATA_LABELS, FREE, LIMITED, TASK_LABELS, areas_text, bus, chip,
                      works_text)
from ._trialview import as_html

SYMBOLS = {api.TABLE: "s", api.SERIES: "t1", api.IMAGE: "o"}
REVIEWED, LIVE = 0, 1
FEW = 5                           # menos modelos que se puedan usar: se dice


def _search(words, pipeline, after, state):
    state.set_status(tr("Asking Hugging Face…"))
    return "found" if after is None else "more", models().search(
        words, pipeline or None, after, state.is_interruption_requested)


def _try(ref, data, state):
    return "trial", trial.run(ref, data, progress=progress_of(state),
                              should_stop=state.is_interruption_requested)


def _inside(entry, repo, state):
    """La ficha y las capas de un modelo sin descargarlo: solo baja las cabeceras."""
    stop = state.is_interruption_requested
    if entry is None:
        entry = models().describe(repo, stop)
    return entry, api.anatomy(models().http, entry, stop)


class OWModelExplorer(FundWidget):
    name = "Model Explorer"
    description = "Explore pretrained models for tables, images and time series, look inside them, " \
                  "download them and try them with your data."
    icon = "icons/modelexplorer.svg"
    priority = 10
    keywords = ["foundation", "pretrained", "hugging face", "download", "catalog", "modelos",
                "fundacionales", "descargar"]

    class Inputs:
        data = Input("Data", Table)

    class Outputs:
        model = Output("Foundation Model", api.ModelRef)
        catalogue = Output("Catalogue", Table)

    data_filter = Setting("")
    task_filter = Setting("")
    licence_filter = Setting("")
    only_fitting = Setting(False)
    only_here = Setting(False)
    search_text = Setting("")
    chosen_model = Setting(None)              # referencia, sin rutas ni pesos
    live_text = Setting("")
    live_kind = Setting("")
    live_area = Setting("")
    live_usable = Setting(False)
    splitter_state = Setting(b"")
    left_state = Setting(b"")

    def __init__(self):
        super().__init__()
        sanitize_settings(self, {
            "data_filter": one_of(("", *DATA_LABELS)), "task_filter": one_of(("", *TASK_LABELS)),
            "licence_filter": one_of(("", "free", "restricted")), "only_fitting": boolean,
            "only_here": boolean, "live_usable": boolean, "search_text": text, "live_text": text,
            "live_kind": one_of(("", *api.PIPELINES)), "live_area": one_of(("", *api.AREAS)),
            "chosen_model": _reference})
        self.data = None
        self.found, self.live_entry = None, None     # lo que salió de la búsqueda en vivo
        self.asking = self.asked = ("", "")          # palabras y tarea: las de ahora y las de found
        self.inside, self.inside_failure = {}, None  # {versión: radiografía}
        self.sizes = {}                              # {repositorio: bytes}, de los ya mirados
        self.trials, self.trial_failure = {}, {}     # con los datos de ahora
        self.trying = ""
        self.sent = None
        self.own = []                                # modelos guardados que no son del catálogo

        box = self.filters = self.tbox(self.controlArea, "Filter")
        self.search_edit = QLineEdit(self.search_text)
        self.search_edit.setClearButtonEnabled(True)
        self.bind(self.search_edit.setPlaceholderText, "Words in the name")
        self.search_edit.textChanged.connect(lambda t: self._filter_set("search_text", t))
        box.layout().addWidget(self.search_edit)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        box.layout().addLayout(form)
        self.data_combo = self._choice(form, "Data:", "data_filter", DATA_LABELS)
        self.task_combo = self._choice(form, "Task:", "task_filter", TASK_LABELS)
        self.licence_combo = self._choice(form, "Licence:", "licence_filter", {
            "free": "Free to use", "restricted": "Research only"})
        self.fit_check = self._check(box, "only_fitting", "Fits on my computer",
                                     "By its size, with the memory and the space of this "
                                     "computer. It is an estimate.")
        self.here_check = self._check(box, "only_here", "Already downloaded")

        box = self.tbox(self.controlArea, "Your data")
        self.data_note = Note()
        box.layout().addWidget(self.data_note)

        box = self.tbox(self.controlArea, "Engine")
        self.engine_box = EngineBox(self)
        box.layout().addWidget(self.engine_box)
        gui.rubber(self.controlArea)

        # - modelos -
        self.map = plot(left=TimeAxis("left"), bottom=LogAxis("bottom", lambda v: size(v * 1e6)))
        self.map.setMinimumHeight(150)
        self.names = PointNames(self.map)
        self.legend = Note()
        self.legend.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        top = QWidget()
        lay = QVBoxLayout(top)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self.legend)
        lay.addWidget(self.map, 1)
        self.cards = CardList()
        self.cards.changed.connect(lambda: self._choose(self.cards.chosen))
        self.count_label = QLabel()
        low = QWidget()
        lay = QVBoxLayout(low)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.count_label)
        lay.addWidget(self.cards, 1)
        self.left = QSplitter(Qt.Orientation.Vertical)
        self.left.addWidget(top)
        self.left.addWidget(low)
        self.left.setSizes([260, 380])
        self.left.setChildrenCollapsible(False)

        # - búsqueda en vivo -
        live = QWidget()
        lay = QVBoxLayout(live)
        lay.setContentsMargins(0, 6, 0, 0)
        row = QHBoxLayout()
        self.live_edit = QLineEdit(self.live_text)
        self.bind(self.live_edit.setPlaceholderText, "What to look for, or nothing")
        self.live_edit.textChanged.connect(lambda t: setattr(self, "live_text", t))
        self.live_edit.returnPressed.connect(self.search_live)
        self.live_combo = self.tchoice("live_kind", [("", "Any task")] + [
            (k, _PIPELINE_NAMES[k]) for k in api.PIPELINES])
        self.area_combo = self.tchoice("live_area", [("", "Any area")] + list(
            AREA_LABELS.items()), self._show_live)
        self.bind(self.area_combo.setToolTip, "Among the models already fetched.")
        for combo in (self.live_combo, self.area_combo):
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(14)
        self.live_button = QPushButton()
        self.live_button.setAutoDefault(False)
        self.bind(self.live_button.setText, "Search in Hugging Face")
        self.live_button.clicked.connect(self.search_live)
        self.stop_button = QPushButton()
        self.stop_button.setAutoDefault(False)
        self.bind(self.stop_button.setText, "Stop")
        self.stop_button.clicked.connect(self.halt)
        for w, stretch in ((self.live_edit, 1), (self.live_button, 0), (self.stop_button, 0)):
            row.addWidget(w, stretch)
        lay.addLayout(row)
        self.usable_check = QCheckBox()
        self.usable_check.setChecked(self.live_usable)
        self.bind(self.usable_check.setText, "Only those I can use")
        self.bind(self.usable_check.setToolTip, "Those that this add-on knows how to use and can "
                                                "get.")
        self.usable_check.toggled.connect(self._usable_set)
        row = QHBoxLayout()
        row.addWidget(self.live_combo)
        row.addWidget(self.area_combo)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addWidget(self.usable_check)
        self.live_note = Note()
        self.live_note.setOpenExternalLinks(False)       # los suyos llevan a una ficha de aquí
        self.live_note.linkActivated.connect(self.show_reviewed)
        lay.addWidget(self.live_note)
        self.table = RowsTable([
            Column("Model", lambda m: m["repo"], width=190),
            Column("Usable", lambda m: _usable(m)[0], lambda m: _usable(m)[1],
                   right=False, tip=lambda m: _usable(m)[2], width=74,
                   about="If this add-on knows how to use it."),
            Column("Task", lambda m: works_text(_works(m), True), tip=_about_works, width=158,
                   about="What its authors declare. It may do others that they do not say."),
            Column("Area", lambda m: areas_text(m["areas"]) or None,
                   lambda m: areas_text(m["areas"]) or "–", tip=_about_areas, width=90,
                   about="Where its authors say it is useful, by its labels and the data it was "
                         "trained with. General: not for one area only. A dash: they do not say "
                         "it."),
            Column("Size", self._size_of, lambda m: size(self._size_of(m)) or "–", right=True,
                   tip=self._about_size, width=64,
                   about="Approximate, according to Hugging Face. The exact one, when looking "
                         "inside."),
            Column("Updated", lambda m: m["updated"] or None, lambda m: (m["updated"] or "–")[:10],
                   about="The last time its authors changed it in Hugging Face.", width=80),
            Column("Licence", lambda m: m["licence"] or "", lambda m: m["licence"] or "?",
                   color=lambda m: LIMITED if m["restricted"] else FREE, width=120,
                   about="Green: free to use. Orange: read its terms."),
            Column("Downloads", lambda m: m["downloads"], lambda m: num(m["downloads"], 0),
                   about="In the last month, according to Hugging Face.")],
            key=lambda m: m["repo"], multiple=False)
        self.table.changed.connect(self._live_chosen)
        lay.addWidget(self.table, 1)
        self.more_button = self._button("More models", self.search_more)
        self.all_button = self._button("See them all", self._see_all)
        row = QHBoxLayout()
        row.addWidget(self.more_button)
        row.addWidget(self.all_button)
        row.addStretch(1)
        lay.addLayout(row)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.left, "")
        self.tabs.addTab(live, "")
        self.bind_fn(lambda: self.tabs.setTabText(REVIEWED, tr("Reviewed models")))
        self.bind_fn(lambda: self.tabs.setTabText(LIVE, tr("More in Hugging Face")))
        self.tabs.currentChanged.connect(self._tab_changed)

        # - ficha -
        self.details, self.more = Note(), Note()
        self.anatomy = AnatomyView()
        self.inside_note, self.trial_note = Note(), Note()
        self.boxes = {}                              # una por modelo: ver otro no para la descarga
        self.box_place = QVBoxLayout()
        self.try_button = self._button("Try with my data", self.try_model)
        self.inside_button = self._button("Look inside (uses the network)", self.look_inside)
        self.delete_button = self._button("Delete from this computer…", self.delete_model)
        side = QWidget()
        lay = QVBoxLayout(side)
        lay.addWidget(self.details)
        lay.addLayout(self.box_place)
        for w in (self.try_button, self.trial_note, self.more, self.inside_button,
                  self.inside_note, self.anatomy, self.delete_button):
            lay.addWidget(w)
        lay.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(side)
        scroll.setMinimumWidth(300)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(self.tabs)
        self.splitter.addWidget(scroll)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setSizes([790, 320])
        self.mainArea.layout().addWidget(self.splitter)
        for s, attr in ((self.splitter, "splitter_state"), (self.left, "left_state")):
            if getattr(self, attr):
                s.restoreState(getattr(self, attr))
            s.splitterMoved.connect(
                lambda *_, s=s, attr=attr: setattr(self, attr, bytes(s.saveState())))
        self.look = Job(self, self._seen, self._not_seen)
        bus.changed.connect(self._stored_changed)
        self.i18n_init("modelexplorer")
        self.busy(False)
        self.retranslate_dynamic()
        self._current_changed()

    def sizeHint(self):
        return QSize(1340, 800)

    def _box(self, entry):
        """Enseña la caja de descarga de un modelo y esconde las demás, que siguen a lo suyo."""
        version = entry.version_id if entry is not None else None
        for v, b in list(self.boxes.items()):
            if v == version:
                continue
            if b.working or b.paused:
                b.setMaximumHeight(0)
            else:
                b.shutdown()
                b.hide()
                b.deleteLater()
                del self.boxes[v]
        if entry is None:
            return None
        box = self.boxes.get(version)
        if box is None:
            box = self.boxes[version] = ReadyBox()
            self.box_place.addWidget(box)
        box.setMaximumHeight(16777215)
        box.look(entry=entry)
        return box

    # - controles -
    def _choice(self, form, title, attr, labels):
        combo = QComboBox()
        for key in ("", *labels):
            combo.addItem("", key)
        self.titems(combo, ["Any", *labels.values()])
        combo.setCurrentIndex(combo.findData(getattr(self, attr)))
        combo.activated.connect(lambda i: self._filter_set(attr, combo.itemData(i)))
        label = QLabel()
        self.bind(label.setText, title)
        form.addRow(label, combo)
        return combo

    def _check(self, box, attr, key, tip=None):
        c = QCheckBox()
        c.setChecked(getattr(self, attr))
        self.bind(c.setText, key)
        if tip:
            self.bind(c.setToolTip, tip)
        c.toggled.connect(lambda on: self._filter_set(attr, on))
        box.layout().addWidget(c)
        return c

    def _button(self, key, call):
        b = QPushButton()
        b.setAutoDefault(False)
        self.bind(b.setText, key)
        b.clicked.connect(call)
        return b

    # - entradas -
    @Inputs.data
    def set_data(self, data):
        if self.trying:
            self.halt()
            self.trying = ""
        self.data, self.trials, self.trial_failure = data, {}, {}
        self.clear_notes()

    def handleNewSignals(self):
        self.show_models()
        self._show_details()

    # - modelos que se ven -
    def entries(self):
        return list(models().catalog) + self.own

    def _read_store(self):
        """Los modelos guardados que no están en el catálogo se ven también."""
        m = models()
        known = {e.version_id for e in m.catalog}
        self.here, self.own = set(), []
        for v in m.store.versions():
            self.here.add(v["id"])
            if v["id"] not in known:
                entry = _entry_of(v, m)
                if entry is not None:
                    self.own.append(entry)

    def shown(self):
        words, out = self.search_text.lower().split(), []
        for e in self.entries():
            if self.data_filter and e.data != self.data_filter \
                    or self.task_filter and self.task_filter not in e.tasks \
                    or self.licence_filter and (self.licence_filter == "restricted") \
                    != e.licence.restricted \
                    or self.only_here and e.version_id not in self.here \
                    or not all(w in (e.name + " " + e.family + " " + e.repo).lower()
                               for w in words) \
                    or self.only_fitting and api.fits_here(models(), e) is not None:
                continue
            out.append(e)
        return out

    def _filter_set(self, attr, value):
        if getattr(self, attr) != value:
            setattr(self, attr, value)
            self.show_models()

    def _fits(self, entry):
        if self.data is None:
            return None
        why = trial.admits(api.ModelRef.of_entry(entry), self.data)
        return why is None, why

    # - elección -
    @property
    def chosen_key(self):
        """Clave de la ficha elegida: por su versión y, si el catálogo ha cambiado, por su clave."""
        if self.chosen_model is None:
            return ""
        for e in self.entries():
            if e.version_id == self.chosen_model["version"]:
                return e.key
        return next((e.key for e in self.entries()
                     if e.key and e.key == self.chosen_model["key"]), "")

    def _choose(self, key):
        entry = next((e for e in self.entries() if e.key == key), None)
        if entry is not None:
            self.chosen_model = api.ModelRef.of_entry(entry).to_dict()
            self._current_changed()
            self._draw_map()

    def current(self):
        """La ficha que se enseña, o ``None``. En la búsqueda en vivo, tras mirar por dentro."""
        if self.tabs.currentIndex() == LIVE:
            row = self._live_row()
            if row is None or self.live_entry is None \
                    or self.live_entry.repo.lower() != row["repo"].lower():
                return None
            return self.live_entry
        key = self.chosen_key
        return next((e for e in self.entries() if e.key == key), None)

    def _live_row(self):
        rows = self.table.selected()
        return rows[0] if rows else None

    def _live_chosen(self):
        self.look.cancel()
        self.inside_failure = None
        self._current_changed()

    def _tab_changed(self, tab):
        self.filters.setEnabled(tab == REVIEWED)         # la búsqueda en vivo tiene los suyos
        self._current_changed()

    def _current_changed(self):
        entry = self.current()
        if self.trying and (entry is None or entry.version_id != self.trying):
            self.halt()
            self.trying = ""
        self._show_details()
        self.send_model()

    def send_model(self):
        """Del catálogo sale aunque no esté descargado: quien lo use sabrá conseguirlo."""
        entry = self.current()
        usable = entry is not None and entry.adapter and (
            entry.version_id in self.here or any(
                e.version_id == entry.version_id for e in models().catalog))
        self.Outputs.model.send(api.ModelRef.of_entry(entry) if usable else None)

    # - búsqueda en vivo -
    def search_live(self):
        """La red se usa aquí y en ``search_more``, al pulsar, y en «Look inside» y «Download»."""
        self.clear_notes()
        self.trying = ""
        self.live_entry, self.inside_failure = None, None
        self.asking = self.live_text, self.live_kind
        self.launch(_search, *self.asking, None)

    def search_more(self):
        """Los siguientes de la última búsqueda, aunque ya se haya escrito otra cosa."""
        self.clear_notes()
        self.trying = ""
        self.launch(_search, "", "", self.found)

    def _size_of(self, m):
        return self.sizes.get(m["repo"].lower(), m["size"])

    def _about_size(self, m):
        if self._size_of(m) is None:
            return tr("Hugging Face does not give its size in the list. It may be seen when "
                      "looking inside.")
        return tr("Exact size of the download.") if m["repo"].lower() in self.sizes else tr(
            "Approximate, according to Hugging Face. The exact one, when looking inside.")

    def _usable_set(self, on):
        self.live_usable = on
        self._show_live()

    def _live_rows(self):
        rows = self.found.rows if self.found is not None else []
        return [m for m in rows if (not self.live_usable or _usable(m)[0] >= 2)
                and (not self.live_area or self.live_area in m["areas"])]

    def _see_all(self):
        self.live_area = ""
        self.area_combo.setCurrentIndex(0)
        self.usable_check.setChecked(False)
        self._show_live()

    def _show_live(self):
        """Las filas que tocan, sin mover la tabla ni perder la elegida si sigue estando."""
        before = self.table.selected_keys()
        self.table.set_rows(self._live_rows(), still=True)
        self._show_live_note()
        if self.table.selected_keys() != before:
            self._live_chosen()

    # - mirar por dentro -
    def look_inside(self):
        entry, row = self.current(), self._live_row()
        if entry is None and row is None:
            return
        self.inside_failure = None
        self.look.start(_inside, entry, None if entry is not None else row["repo"])
        self._show_inside()

    def _seen(self, result):
        entry, found = result
        if self.tabs.currentIndex() == LIVE and self._live_row() is not None \
                and self._live_row()["repo"].lower() == entry.repo.lower():
            self.live_entry = entry
        self.inside[entry.version_id] = found
        if self.sizes.get(entry.repo.lower()) != entry.size:
            self.sizes[entry.repo.lower()] = entry.size
            self._show_live()
        self._current_changed()

    def _not_seen(self, error):
        if not isinstance(error, (LocalizedError, OSError)):
            raise error
        self.inside_failure = readable(error)
        self._show_inside()

    def _own_anatomy(self, entry):
        """La de un modelo descargado se lee del disco: cuesta milésimas y no usa la red."""
        try:
            spec = models().store.spec(entry.version_id)
            return {n: safetensors.read(f["path"]) for n, f in spec["files"].items()
                    if n.endswith(".safetensors")}
        except (LocalizedError, OSError):
            return None

    # - probar -
    def try_model(self):
        entry = self.current()
        if entry is None or self.data is None:
            return
        self.clear_notes()
        self.trying = entry.version_id
        self.trial_failure.pop(self.trying, None)
        self.launch(_try, api.ModelRef.of_entry(entry), self.data)
        self._show_trial(entry)

    # - borrar -
    def delete_model(self):
        entry = self.current()
        if entry is None:
            return
        box = QMessageBox(QMessageBox.Icon.Question, tr("Delete {}").format(entry.name), tr(
            "{} is deleted from this computer. To use it again you will have to download it "
            "({}).").format(entry.name, size(entry.size)), parent=self)
        yes = box.addButton(tr("Delete"), QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(box.addButton(tr("Cancel"), QMessageBox.ButtonRole.RejectRole))
        box.exec()
        if box.clickedButton() is yes:
            self.really_delete(entry)

    def really_delete(self, entry):
        self.clear_notes()
        try:
            models().store.delete(entry.version_id)
            models().store.clean()
        except (LocalizedError, OSError) as e:
            self.problem(e)
        bus.changed.emit()

    # - tareas -
    def busy(self, value):
        self.live_button.setEnabled(not value)
        self.more_button.setEnabled(not value)
        self.stop_button.setVisible(value and not self.trying)

    def completed(self, result):
        kind, value = result
        if kind == "found":
            self.found, self.asked = value, self.asking
            self.table.set_rows(self._live_rows(), keep=())
            self.table.scrollToTop()
            self._show_live_note()
            self._current_changed()
        elif kind == "more":
            self.found = value
            self._show_live()
        else:
            self.trials[value.ref.version], self.trying = value, ""
            self._show_details()

    def on_exception(self, ex):
        version, self.trying = self.trying, ""
        if version and isinstance(ex, (LocalizedError, OSError)) \
                and not isinstance(ex, api.Cancelled):
            self._over()
            self.trial_failure[version] = readable(ex)      # se enseña en la ficha del modelo
            self._show_details()
        else:
            super().on_exception(ex)

    def halt(self):
        super().halt()
        self.trying = ""
        self._show_details()

    def _stored_changed(self):
        self.show_models()
        self._current_changed()

    def onDeleteWidget(self):
        bus.changed.disconnect(self._stored_changed)
        self.engine_box.shutdown()
        for b in self.boxes.values():
            b.shutdown()
        self.look.shutdown()
        super().onDeleteWidget()

    # - vistas -
    def retranslate_dynamic(self):
        self.table.retranslate()
        self.engine_box.retranslate()
        for b in self.boxes.values():
            b.retranslate()
        self.legend.setText(tr(
            "■ tables &nbsp; ▲ time series &nbsp; ● images &nbsp;&nbsp;&nbsp; "
            "<span style='color:{}'>free to use</span> &nbsp; "
            "<span style='color:{}'>research only</span> &nbsp;&nbsp;&nbsp; "
            "filled: on this computer").format(FREE, LIMITED))
        self._show_live_note()
        self.show_models()
        self._show_details()

    def show_models(self):
        self._read_store()
        found = self.shown()
        cards = [Card(e, e.version_id in self.here, self._fits(e)) for e in found]
        cards.sort(key=lambda c: c.fits is not None and not c.fits[0])      # estable
        self.cards.set_cards(cards, self.chosen_key)
        self.count_label.setText(tr("{} of {} models").format(len(found), len(self.entries())))
        self._draw_map()
        self._show_data_note()
        now = tuple((e.version_id, e.version_id in self.here) for e in found)
        if now != self.sent:                          # el idioma y el tema no cambian la tabla
            self.sent = now
            self.Outputs.catalogue.send(self._table(found))

    def _show_data_note(self):
        if self.data is None:
            self.data_note.setText(tr("Connect data to see which models can use them, and to try "
                                      "the downloaded ones."))
            return
        good = sum(c.fits[0] for c in self.cards.cards.cards)
        self.data_note.setText("<b>%s</b><br>%s" % (
            esc(self.data.name), tr("{} of the models shown can use them.").format(good)))

    def _draw_map(self):
        self.map.clear()
        rows = [e for e in self.shown() if e.published and e.size]
        self.map.setLabel("bottom", tr("Download size"))
        if not rows:
            self.names.set([], [], [])
            return
        x = {e.key: np.log10(e.size / 1e6) for e in rows}
        y = {e.key: _date(e.published) for e in rows}
        chosen = self.chosen_key
        ink = self.map.palette().color(self.map.foregroundRole())
        for e in rows:
            color = LIMITED if e.licence.restricted else FREE
            here = e.version_id in self.here
            fits = self._fits(e)
            dot = dots([x[e.key]], [y[e.key]], color, 17 if e.key == chosen else 12,
                       230 if here else 60, data=[e.key], symbol=SYMBOLS[e.data],
                       tip=lambda k, name=e.name: name,
                       outline=ink if e.key == chosen else color)
            if fits is not None and not fits[0]:
                dot.setOpacity(.3)
            dot.sigClicked.connect(lambda _, pts, *a: self._picked(pts[0].data()))
            self.map.addItem(dot)
        xs, ys = list(x.values()), list(y.values())
        pad = max((max(ys) - min(ys)) * .12, 60 * 86400)
        self.map.setXRange(min(xs) - .25, max(xs) + .3, padding=0)
        self.map.setYRange(min(ys) - pad, max(ys) + pad, padding=0)
        self.names.set(xs, ys, [e.name for e in rows])

    def _picked(self, key):
        self._choose(key)
        self.cards.choose(key)

    def _show_live_note(self):
        found, shown = self.found, len(self.table.rows_model.rows)
        more = found is not None and bool(found.more)
        few = found is not None and bool(self.live_usable or self.live_area) \
            and shown < min(FEW, len(found.rows))
        self.more_button.setVisible(more)
        self.all_button.setVisible(few)
        orange = "<span style='color:%s'>%%s</span>" % ORANGE
        if found is None:
            lines = [tr("Thousands of models that other people publish. Searching asks Hugging "
                        "Face for a list: your data are not sent.")]
        elif found.rows:
            lines = ["<b>%s</b> %s" % (
                tr("{} of the {} models fetched.").format(num(shown, 0), num(len(found.rows), 0)),
                tr("Hugging Face has more.") if more else tr("Hugging Face has no more that fit."))]
            if few:
                lines.append(orange % " ".join((
                    (tr("Few of them are so.") if shown else tr("None of them is so."))
                    if self.live_area else
                    tr("This add-on can use few of them.") if shown else
                    tr("This add-on cannot use any of them yet."),
                    tr("Ask for more, or see them all.") if more else tr("See them all."))))
            if shown:
                lines.append(tr("Choose one and look inside to see its terms and its size. They "
                                "have not been reviewed for this add-on."))
        elif found.failures:
            lines = [tr("The tasks that did answer have no model that fits.")]
        else:
            lines = [tr("Hugging Face has no model that fits. Try with other words, or with any "
                        "task.")]
        if found is not None and found.failures:
            lines.append(orange % esc(" ".join((
                tr("Not everything could be asked ({}).").format(
                    ", ".join(tr(_PIPELINE_NAMES[k]) for k in found.failures)),
                msg_text(next(iter(found.failures.values()))),
                tr("Press More models to ask again.")))))
        also = self._also()
        if also:
            lines.append(tr("Among the reviewed models, these also do it: {}").format(", ".join(
                "<a href='%s'>%s</a>" % (esc(e.key), esc(e.name)) for e in also)))
        self.live_note.setText("<br>".join(lines))

    def _also(self):
        """Los revisados que hacen la tarea buscada y no han salido, con los filtros de la lista."""
        words, kind = self.asked
        if self.found is None or not kind:
            return []
        return [e for e in models().also(kind, self.found.rows, words)
                if not self.live_area or self.live_area in e.areas]

    def show_reviewed(self, key):
        """Va a la ficha de un modelo revisado, aunque los filtros de la izquierda lo escondan."""
        if key not in [e.key for e in self.shown()]:
            self.search_edit.clear()
            for combo in (self.data_combo, self.task_combo, self.licence_combo):
                combo.setCurrentIndex(0)
            self.data_filter = self.task_filter = self.licence_filter = ""
            self.fit_check.setChecked(False)
            self.here_check.setChecked(False)
            self.show_models()
        self.tabs.setCurrentIndex(REVIEWED)
        self._picked(key)

    def _show_details(self):
        entry = self.current()
        row = self._live_row() if self.tabs.currentIndex() == LIVE else None
        for w in (self.try_button, self.trial_note, self.delete_button, self.more):
            w.hide()
        if entry is None:
            self._box(None)
            if row is None:
                self.details.setText(tr("Choose a model to see it."))
            else:
                self.details.setText("<br>".join([
                    "<b>%s</b>" % esc(row["repo"]), *_purpose(_works(row), row["areas"]),
                    chip(row["restricted"], row["licence"] or tr("Unknown licence"))]))
            self._show_inside()
            return
        here = entry.version_id in self.here
        self.details.setText(self._story(entry))
        about = [localized(t) for t in (entry.notes,) if t]
        if entry.trained_on:
            about.append(tr("Trained with: {}").format(localized(entry.trained_on)))
        self.more.setText("<br>".join(esc(t) for t in about))
        self.more.setVisible(bool(about))
        if entry.adapter is None:
            self._box(None)
            self.more.setText("<br>".join([self.more.text()] * bool(about) + [tr(
                "This add-on does not know how to use this family of models yet.")]))
            self.more.show()
        else:
            self._box(entry)
        self.delete_button.setVisible(here)
        self._show_trial(entry)
        self._show_inside()

    def _story(self, e):
        lic = e.licence
        lines = ["<span style='font-size:large'><b>%s</b></span>" % esc(e.name)]
        lines += _purpose(e.works, e.areas)
        facts = [size(e.size)]
        if e.parameters:
            facts.append(tr("{} parameters").format(parameters(e.parameters)))
        if e.published:
            facts.append(e.published)
        lines.append(" · ".join(facts))
        lines.append("%s <a href='%s'>%s</a>" % (chip(lic.restricted), esc(lic.url or e.page),
                                                 esc(lic.name)))
        if lic.restricted:
            lines.append("<span style='color:%s'>%s</span>" % (GREY, esc(
                localized(lic.summary) if lic.summary else
                tr("Its licence is not one of the usual free ones: read it before using the "
                   "model."))))
        lines.append("<a href='%s'>%s</a>" % (esc(e.page), esc(tr("Its page: {}").format(e.repo))))
        why = api.fits_here(models(), e)
        if why is not None:
            lines.append("<span style='color:%s'>%s</span>" % (ORANGE, esc(msg_text(why))))
        fits = self._fits(e)
        if fits is not None and not fits[0]:
            lines.append("<span style='color:%s'>%s %s</span>" % (
                ORANGE, tr("Not for your data:"), esc(msg_text(fits[1]))))
        elif fits is not None:
            for w in trial.advice(e.limits, api.ModelRef.of_entry(e), self.data):
                lines.append("<span style='color:%s'>%s</span>" % (ORANGE, esc(msg_text(w))))
        return "<br>".join(lines)

    def _show_trial(self, entry):
        here = entry.version_id in self.here
        fits = self._fits(entry)
        working = self.trying == entry.version_id
        self.try_button.setVisible(bool(here and fits and fits[0]))
        self.try_button.setEnabled(not working and self._can_run(entry))
        failure, result = self.trial_failure.get(entry.version_id), self.trials.get(
            entry.version_id)
        if working:
            self.trial_note.setText(tr("Trying it with your data…"))
        elif failure is not None:
            self.trial_note.setText("<span style='color:%s'>%s</span>" % (
                RED, esc(msg_text(failure))))
        elif result is not None:
            self.trial_note.setText(as_html(result))
        self.trial_note.setVisible(bool(working or failure is not None or result))

    def _can_run(self, entry):
        box = self.boxes.get(entry.version_id)
        return box is not None and box.ready

    def _show_inside(self):
        entry = self.current()
        looking = self.look.task is not None
        live = self.tabs.currentIndex() == LIVE and self._live_row() is not None
        found = None
        if entry is not None:
            found = self.inside.get(entry.version_id)
            if not found and entry.version_id in self.here:
                found = self.inside[entry.version_id] = self._own_anatomy(entry) or {}
        self.anatomy.set_anatomy(found)
        self.inside_button.setVisible(found is None and (entry is not None or live))
        self.inside_button.setEnabled(not looking)
        note = ""
        if looking:
            note = tr("Reading its description, without downloading it…")
        elif self.inside_failure is not None:
            note = "<span style='color:%s'>%s</span>" % (RED, esc(msg_text(self.inside_failure)))
        elif found:
            note = "<b>%s</b>" % tr("Inside, block by block")
        elif found is not None:
            note = tr("Its layers can be seen once it is downloaded: its file has no index.")
        self.inside_note.setText(note)
        self.inside_note.setVisible(bool(note))

    # - salida -
    def _table(self, entries):
        if not entries:
            return None
        yes = ("no", "yes")
        domain = Domain(
            [DiscreteVariable("data", tuple(DATA_LABELS)),
             ContinuousVariable("size (MB)", number_of_decimals=1),
             ContinuousVariable("parameters (millions)", number_of_decimals=1),
             TimeVariable("published", have_date=1), DiscreteVariable("research only", yes),
             DiscreteVariable("downloaded", yes), DiscreteVariable("can be fine-tuned", yes)],
            None, [StringVariable(n) for n in ("model", "tasks", "licence", "repository",
                                               "page")])
        x = [[list(DATA_LABELS).index(e.data), e.size / 1e6,
              e.parameters / 1e6 if e.parameters else np.nan,
              _date(e.published) if e.published else np.nan, e.licence.restricted,
              e.version_id in self.here, bool(e.can_tune)] for e in entries]
        metas = [[e.name, ", ".join(e.tasks), e.licence.name, e.repo, e.page] for e in entries]
        out = Table.from_numpy(domain, np.array(x, dtype=float), None,
                               np.array(metas, dtype=object))
        out.name = "Foundation models"
        return out

    def send_report(self):
        entry = self.current()
        if entry is None:
            return
        self.report_items(((tr("Model"), entry.name), (tr("Licence"), entry.licence.name),
                           (tr("Page"), entry.page), (tr("Size"), size(entry.size))))
        result = self.trials.get(entry.version_id)
        if result is not None:
            self.report_name(tr("Tried with your data"))
            self.report_raw(as_html(result))


class TimeAxis(LogAxis):
    """Eje de años."""

    def __init__(self, orientation):
        super().__init__(orientation, None)

    def tickValues(self, low, high, _):
        years = range(datetime.utcfromtimestamp(low).year,
                      datetime.utcfromtimestamp(high).year + 2)
        step = 1 if len(years) > 3 else .5
        marks = [_date("%d-01-01" % y) for y in years]
        if step == .5:
            marks += [_date("%d-07-01" % y) for y in years]
        return [(1, [v for v in sorted(marks) if low <= v <= high])]

    def tickStrings(self, values, scale, spacing):
        return [(lambda d: str(d.year) if d.month == 1 else "%d-07" % d.year)(
            datetime.utcfromtimestamp(v)) for v in values]


_PIPELINE_NAMES = {
    "tabular-classification": "Tables: classification",
    "tabular-regression": "Tables: regression",
    "time-series-forecasting": "Time series: forecasting",
    "image-classification": "Images: classification",
    "image-feature-extraction": "Images: representation",
    "zero-shot-image-classification": "Images: classification by name"}


def _works(m):
    return m["declared"] or ((m["data"], m["tasks"]),)


def _purpose(works, areas):
    """Para qué vale y en qué áreas, en la ficha: lo mismo que en la lista."""
    return [esc(works_text(works))] + (
        [esc(tr("Area: {}").format(areas_text(areas)))] if areas else [])


def _tip(lines):
    """Con formato siempre: lo que viene de fuera va escapado y no se interpreta."""
    return "<p>%s</p>" % "<br>".join(esc(t) for t in lines)


def _about_works(m):
    lines = [works_text(_works(m))]
    if not m["declared"]:
        return _tip(lines + [tr("Reviewed for this add-on.")])
    lines.append(tr("It is what its authors declare. It may do others that they do not say."))
    if m["adapter"] and api.EMBEDDING in m["tasks"] and not any(
            api.EMBEDDING in tasks for _, tasks in m["declared"]):
        lines.append(tr("Its representation of the images can also be used."))
    return _tip(lines)


def _about_areas(m):
    lines = ["%s: %s" % (tr(AREA_LABELS[a]), tr(_AREA_SOURCES[source]))
             for a, source in m["areas"].items()] or [
        tr("Its authors do not declare any area, or not one that this add-on recognises.")]
    if m["reports"]:
        lines.append(tr("Its authors report results on: {}").format(", ".join(m["reports"])))
    return _tip(lines)


_AREA_SOURCES = {api.TAGS: "Its authors declare it in its labels.",
                 api.DATA: "By the data sets that its authors declare.",
                 api.FAMILY: "By its family of models, reviewed for this add-on.",
                 api.REVIEWED: "Reviewed for this add-on."}


def _date(text_):
    return float(np.datetime64(text_[:10], "s").astype(np.int64))


def _usable(m):
    """Si el add-on puede usar un modelo de la búsqueda (2 o más: sí), y cómo se dice, en corto y
    en largo."""
    if m["adapter"] is None:
        return 0, tr("Not yet"), tr("This add-on does not know how to use this family of models yet.")
    if m["safe"] is False:
        return 0, tr("Unsafe"), tr("Its main folder has no weights in the safe format "
                                          "(.safetensors).")
    return {api.GATED: (1, tr("On request"), tr("Its authors ask to request access")),
            api.LOGIN: (2, tr("Sign in"), tr("Yes, signing in with its authors"))}.get(
                m["access"], (3, tr("Yes"), ""))


def _reference(value):
    if value is None:
        return None
    ref = api.ModelRef.from_dict(value) if isinstance(value, dict) else None
    if ref is None:
        raise ValueError(value)
    return ref.to_dict()


def _entry_of(m, all_):
    """Una ficha como las del catálogo para un modelo guardado que no está en él."""
    ref = api.ModelRef.of_manifest(m, all_.catalog)
    if ref is None:
        return None
    lic, origin = m["licence"], m["origin"] or {}
    return _Stored(
        m["id"], ref.name, ref.name, ref.data, ref.tasks, origin.get("repo") or "",
        origin.get("commit") or "", (_Kept(sum(f["size"] for f in m["files"].values())),),
        api.Licence(lic["id"], lic.get("name") or lic["id"], lic.get("url") or "",
                    lic["restricted"], lic.get("text_id"), lic.get("summary") or {}),
        m["adapter"], published=(m["created"] or "")[:10], reviewed=False)


class _Stored(api.Entry):
    """Lo que no está en el catálogo se conoce por su identificador en el almacén."""

    @property
    def version_id(self):
        return self.key


class _Kept:
    """El tamaño de un modelo guardado, como si fuera un solo fichero."""
    path = target = convert = ""
    digest, converted = "", {}

    def __init__(self, size_):
        self.size = size_


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWModelExplorer).run()
