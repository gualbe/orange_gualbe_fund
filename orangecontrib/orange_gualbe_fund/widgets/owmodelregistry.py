# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Model Registry: los modelos guardados, su parentesco, sus evaluaciones y lo que ocupan."""
import os
from datetime import datetime

import numpy as np
from AnyQt.QtCore import QSignalBlocker, QSize, Qt, QTimer
from AnyQt.QtGui import QColor
from AnyQt.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                             QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit,
                             QPushButton, QScrollArea, QSizePolicy, QSplitter, QTabWidget,
                             QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from Orange.data import (ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table,
                         TimeVariable)
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Output

from .. import api, scores
from ..core import evaluations, lineage, transfer
from ..core.catalog import DIRECT, Licence
from ..i18n import LocalizedError, localized, msg_text, say, tr
from ..runtime import models
from ._base import FundWidget
from ._common import (BLUE, GREEN, GREY, ORANGE, RED, Bar, Column, Note, RowsTable, boolean, esc,
                      num, plot, sanitize_settings, short, size)
from ._evaluationview import (STATE_LABELS, day, headline, metric_text, metric_title, report_html,
                              standing, show, table)
from ._ready import Job
from ._shared import (DATA_LABELS, LIMITED, TASK_LABELS, ask_licence, bus, chip, licence_line)
from ._trainingview import SILENT, draw, facts as learnt, name_of, value_of

STATE_COLORS = {api.ACTIVE: GREEN, api.VALIDATED: BLUE, api.DRAFT: ORANGE, api.ARCHIVED: GREY}
FORBIDS = {"distribution": "sharing it", "distillation": "training other models with what it answers",
           "commercial": "commercial use"}
DETAILS, COMPARE, SPACE = range(3)
NOT_COMPARABLE = {
    evaluations.OTHER_DATA: "Their evaluations are of different data: their figures cannot be "
                            "compared.",
    evaluations.OTHER_CUTS: "Their evaluations are of the same data, but divided in different "
                            "ways: their figures cannot be compared.",
    evaluations.OTHER_TASK: "Their evaluations are of different tasks: their figures cannot be "
                            "compared.",
    evaluations.UNKNOWN: "Their evaluations do not say which data they are of: their figures cannot "
                         "be compared."}


def title_of(m):
    return m["name"] if m["kind"] == api.BASE else "%s v%d" % (m["name"], m["number"])


def tasks_of(m):
    return ", ".join(tr(TASK_LABELS[t]) if t in TASK_LABELS else str(t) for t in m["tasks"])


def forbids_of(names):
    return ", ".join(tr(FORBIDS[f]) if f in FORBIDS else str(f) for f in names)


class _Terms:
    """Las condiciones de un modelo que llega en un fichero, para enseñarlas como las del catálogo."""
    access = DIRECT

    def __init__(self, record):
        url = str(record.get("url") or "")
        self.record, self.name = record, str(record["subject"])
        # el fichero lo ha podido escribir cualquiera: de sus enlaces, solo páginas web
        self.licence = Licence(record["id"], str(record.get("name") or record["id"]),
                               url if url.startswith("https://") else "", True)

    def licence_record(self):
        return self.record


class ExportDialog(QDialog):
    """Lo que hay que saber antes de exportar, y si va con su modelo base."""

    def __init__(self, m, base, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Export {}").format(title_of(m)))
        self.m, self.base = m, base
        self.note, self.check = Note(), QCheckBox()
        self.note.setMinimumWidth(420)
        weigh = lambda v: sum(f["size"] for f in v["files"].values())
        if base is not None:
            self.check.setText(tr("Include its base model, {} ({} more)").format(
                base["name"], size(weigh(base))))
            self.check.setChecked(True)
        self.check.setVisible(base is not None)
        self.check.toggled.connect(self.show_note)
        buttons = QDialogButtonBox()
        buttons.addButton(tr("Choose where…"), QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(tr("Cancel"), QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        for w in (self.note, self.check, buttons):
            lay.addWidget(w)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.show_note()

    def show_note(self):
        lines = [esc(tr("The file takes its weights, its history and its evaluations, but none of "
                        "your data."))]
        lines += ["<span style='color:%s'>%s</span>" % (LIMITED, esc(msg_text(w)))
                  for w in transfer.export_warnings(self.m, self.base, self.check.isChecked())]
        self.note.setText("<br><br>".join(lines))
        self.adjustSize()


def _export(version, path, with_base, state):
    return "exported", models().export_version(
        version, path, with_base, lambda done, total: _tell(state, done, total),
        state.is_interruption_requested)


def _import(path, state):
    before = {m["id"] for m in models().store.versions()}
    m = models().import_version(path, lambda done, total: _tell(state, done, total),
                                state.is_interruption_requested)
    return "imported", (m, m["id"] in before)


def _tell(state, done, total):
    if total:
        state.set_progress_value(100 * done / total)


def _measure(state):
    """Lo que ocupa cada cosa. El motor son miles de ficheros: tarda."""
    m = models()
    return m.store.usage(), m.store.leftovers(), m.engine.size_on_disk(), \
        api.Trainings(m.store.root).all()


class OWModelRegistry(FundWidget):
    name = "Model Registry"
    description = "Manage your models and versions: compare them, choose one, export and delete."
    icon = "icons/modelregistry.svg"
    priority = 50
    keywords = ["foundation", "versions", "registry", "export", "import", "versiones", "registro"]

    class Inputs:
        model = Input("Foundation Model", api.ModelRef)

    class Outputs:
        model = Output("Foundation Model", api.ModelRef)
        versions = Output("Versions", Table)

    saved_model = Setting(None)               # referencia al elegido, sin rutas ni pesos
    only_different = Setting(True)
    show_archived = Setting(True)
    splitter_state = Setting(b"")

    def __init__(self):
        super().__init__()
        sanitize_settings(self, {"only_different": boolean, "show_archived": boolean})
        saved = api.ModelRef.from_dict(self.saved_model) if isinstance(self.saved_model, dict) \
            else None
        if saved is None:
            self.saved_model = None
        self.chosen = saved.version if saved else None      # versión elegida, aunque ya no esté
        self.lost = None                                    # nombre de la elegida, si no está
        self.last_name = saved.name if saved else ""
        self.given, self.sent = None, ()
        self.manifests, self.bad, self.usage = {}, {}, {}
        self.space, self.said = None, None
        self.note_of = None                                 # versión cuyas notas se ven

        box = self.tbox(self.controlArea, "This version")
        self.state_note = Note()
        box.layout().addWidget(self.state_note)
        self.buttons = {}
        for key, text, call in (
                ("activate", "Activate", self.activate),
                ("back", "Go back to the previous one", self.go_back),
                ("archive", "Archive", self.archive),
                ("restore", "Take out of the archive", self.restore),
                ("export", "Export…", self.export),
                ("delete", "Delete…", self.delete)):
            self.buttons[key] = b = self._button(text, call)
            box.layout().addWidget(b)
        self.why_note = Note()
        box.layout().addWidget(self.why_note)

        box = self.tbox(self.controlArea, "From a file")
        self.import_button = self._button("Import a model…", self.import_file)
        self.stop_button = self._button("Stop", self.stop)
        self.file_note = Note()
        for w in (self.import_button, self.stop_button, self.file_note):
            box.layout().addWidget(w)
        gui.rubber(self.controlArea)

        self.summary = Note()
        self.archived_check = QCheckBox()
        self.archived_check.setChecked(self.show_archived)
        self.bind(self.archived_check.setText, "Show the archived ones")
        self.archived_check.toggled.connect(self._archived_set)
        top = QHBoxLayout()
        top.addWidget(self.summary, 1)
        top.addWidget(self.archived_check, 0, Qt.AlignmentFlag.AlignTop)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(7)
        self.tree.setAlternatingRowColors(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.currentItemChanged.connect(self._picked)
        self.empty = Note()
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        upper = QWidget()
        lay = QVBoxLayout(upper)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(self.tree, 1)
        lay.addWidget(self.empty, 1)

        self.tabs = QTabWidget()
        self.details = Note()
        self.details.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.notes = QPlainTextEdit()
        self.notes.setMaximumHeight(48)
        self.bind(self.notes.setPlaceholderText, "Write here what you want to remember about it")
        self._write = QTimer(self, singleShot=True)
        self._write.timeout.connect(self.save_notes)
        self.notes.textChanged.connect(lambda: self._write.start(800))
        page = self._page(self.details)
        self.notes_label = QLabel()
        self.bind(self.notes_label.setText, "Your notes:")
        self.curve = plot()                       # cómo aprendió, si se entrenó aquí
        self.curve.setFixedHeight(130)
        self.curve_frame = self.curve.framed()
        self.curve_frame.hide()
        page.layout().addWidget(self.curve_frame)
        page.layout().addWidget(self.notes_label)
        page.layout().addWidget(self.notes)
        self.tabs.addTab(page, "")

        self.other = QComboBox()
        self.other.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.other.setMinimumContentsLength(18)
        self.other.activated.connect(self._other_picked)
        self.other_version = None
        self.different_check = QCheckBox()
        self.different_check.setChecked(self.only_different)
        self.bind(self.different_check.setText, "Only what is different")
        self.different_check.toggled.connect(self._different_set)
        self.compared = Note()
        self.compared.setAlignment(Qt.AlignmentFlag.AlignTop)
        page = self._page(self.compared)
        row, label = QHBoxLayout(), QLabel()
        self.bind(label.setText, "Compare it with:")
        for w in (label, self.other, self.different_check):
            row.addWidget(w)
        row.addStretch(1)
        page.layout().insertLayout(0, row)
        self.tabs.addTab(page, "")

        self.space_table = RowsTable([
            Column("Model", lambda r: r["name"], width=230),
            Column("Takes", lambda r: r["own"], lambda r: size(r["own"]), width=190, bar=lambda r: Bar(
                fill=r["own"] / r["most"], color=r["color"]),
                about="What you would get back by deleting it"),
            Column("Shared", lambda r: r["shared"], lambda r: size(r["shared"])
                   if r["shared"] else "–", width=100,
                   about="Files that other versions also use: they are saved only once")],
            key=lambda r: r["key"], multiple=False)
        self.space_note = Note()
        self.weights_check, self.downloads_check, self.paused_check = (
            QCheckBox() for _ in range(3))
        self.clean_button = self._button("Clean up…", self.clean)
        for c in (self.weights_check, self.downloads_check, self.paused_check):
            c.toggled.connect(self._clean_set)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.addWidget(self.space_table, 1)
        lay.addWidget(self.space_note)
        row = QHBoxLayout()
        checks = QVBoxLayout()
        for c in (self.weights_check, self.downloads_check, self.paused_check):
            checks.addWidget(c)
        row.addLayout(checks, 1)
        row.addWidget(self.clean_button, 0, Qt.AlignmentFlag.AlignBottom)
        lay.addLayout(row)
        self.tabs.addTab(page, "")
        self.bind_fn(lambda: [self.tabs.setTabText(i, tr(t)) for i, t in enumerate(
            ("Details", "Compare", "Space on disk"))])
        self.tabs.currentChanged.connect(self._tab_changed)

        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.addWidget(upper)
        self.splitter.addWidget(self.tabs)
        self.splitter.setSizes([210, 420])
        if self.splitter_state:
            self.splitter.restoreState(self.splitter_state)
        self.splitter.splitterMoved.connect(
            lambda *_: setattr(self, "splitter_state", bytes(self.splitter.saveState())))
        self.mainArea.layout().addWidget(self.splitter)
        self.measure = Job(self, self._measured, self.problem)
        self.stale = True                         # lo que ocupa el disco, por medir
        bus.changed.connect(self.refresh)
        self.i18n_init("modelregistry")
        self.busy(False)
        self.refresh()
        self._fit()

    def sizeHint(self):
        return QSize(1120, 700)

    @staticmethod
    def _page(note):
        """Página con una nota que se desplaza si no cabe."""
        page, scroll = QWidget(), QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(note)
        for w in (scroll.viewport(), note):
            w.setAutoFillBackground(False)
        note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        note.setContentsMargins(0, 0, 14, 0)          # en macOS la barra se pinta encima
        QVBoxLayout(page).addWidget(scroll, 1)
        return page

    def _button(self, key, call):
        b = QPushButton()
        b.setAutoDefault(False)
        self.bind(b.setText, key)
        b.clicked.connect(call)
        return b

    # - entrada y salidas -
    @Inputs.model
    def set_model(self, ref):
        self.given = ref
        if ref is not None:
            self.save_notes()
            self.chosen, self.last_name = ref.version, ref.name
        self.said = None
        self.refresh()

    @property
    def current(self):
        """Manifiesto de la versión elegida, o ``None``."""
        return self.manifests.get(self.chosen)

    def _send(self):
        m = self.current
        ref = api.ModelRef.of_manifest(m, models().catalog) if m is not None else None
        if ref is not None:
            self.saved_model = ref.to_dict()
        if self.sent != (ref,):
            self.sent = (ref,)
            self.Outputs.model.send(ref)

    # - lo guardado -
    def refresh(self):
        """Vuelve a leer el almacén. Se llama también cuando lo cambia otra ventana u otra Orange."""
        good, self.bad = models().store.scan()
        before = self.manifests
        self.manifests = {m["id"]: m for m in good}
        self.usage = models().store.usage()
        if self.current is None and self.given is None and self.chosen not in before \
                and self.saved_model is None and good:
            self.chosen = max(good, key=lambda m: (m["state"] == api.ACTIVE, m["created"]))["id"]
        self.lost = self.last_name if self.chosen and self.current is None else None
        if self.current is not None:
            self.last_name = title_of(self.current)
        self.stale = True
        if self.manifests != before or self.sent == ():
            self.Outputs.versions.send(self._table())
        self._send()
        self.show_all()

    def show_all(self):
        self._show_tree()
        self._show_version()
        self._show_choices()
        self._show_details()
        self._show_comparison()
        self._show_space()

    def _show_tree(self):
        shown = [m for m in self.manifests.values()
                 if self.show_archived or m["state"] != api.ARCHIVED or m["id"] == self.chosen]
        archived = sum(m["state"] == api.ARCHIVED for m in self.manifests.values())
        with QSignalBlocker(self.tree):
            self.tree.clear()
            self.tree.setHeaderLabels([tr(t) for t in (
                "Model", "State", "Last evaluation", "Size", "Tasks", "Licence", "Date")])

            def add(node, parent):
                m = node.manifest
                item = self._item(node)
                (parent.addChild if parent is not None else self.tree.addTopLevelItem)(item)
                for child in node.children:
                    add(child, item)
                item.setExpanded(True)
                if m["id"] == self.chosen:
                    self.tree.setCurrentItem(item)
            for node in lineage.tree(shown):
                add(node, None)
        self.archived_check.setVisible(bool(archived))
        self._show_summary()

    def _show_summary(self):
        total = len(self.manifests)
        self.tree.setVisible(bool(total))
        self.empty.setVisible(not total)
        self.empty.setText("" if total else tr(
            "There are no models on this computer yet.<br>Download one with Model Explorer, or "
            "import a file."))
        own = sum(m["kind"] == api.OWN for m in self.manifests.values())
        lines = []
        if total:
            lines.append(esc(tr("{} downloaded and {} of your own").format(total - own, own)))
        if self.lost:
            lines.append("<span style='color:%s'>%s</span>" % (ORANGE, esc(tr(
                "{} is not on this computer: get it in Model Explorer, or import it.").format(
                    self.lost))))
        if self.bad:
            lines.append("<span style='color:%s'>%s</span>" % (RED, esc(say(
                "{} versions cannot be read, and nothing of theirs is deleted: {}",
                    len(self.bad), "; ".join("%s (%s)" % (k[:30], msg_text(e).rstrip("."))
                                             for k, e in sorted(self.bad.items())[:3])))))
        self.summary.setText("<br>".join(lines))

    def _item(self, node):
        m, last = node.manifest, evaluations.latest(node.manifest)
        lic = m["licence"]
        item = QTreeWidgetItem([
            title_of(m), tr(STATE_LABELS[m["state"]]),
            headline(last) if last else tr("Not evaluated yet"),
            size(self.usage.get(m["id"], {}).get("total")) + "  ", tasks_of(m),
            str(lic.get("name") or lic["id"]), day(m["created"])])
        item.setData(0, Qt.ItemDataRole.UserRole, m["id"])
        item.setForeground(1, QColor(STATE_COLORS[m["state"]]))
        item.setForeground(5, QColor(LIMITED if lic["restricted"] else GREEN))
        item.setForeground(2, QColor(standing(last)[1] if last else GREY))
        item.setTextAlignment(3, int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter))
        for i in range(7):
            item.setToolTip(i, item.text(i))
        if last:
            item.setToolTip(2, "%s\n%s" % (headline(last), standing(last)[0]))
        if node.lost:
            item.setToolTip(0, tr("The version it came from is no longer here."))
        return item

    def _fit(self):
        for i, w in enumerate((220, 84, 200, 80, 160, 110)):
            self.tree.setColumnWidth(i, w)

    def _picked(self, item, _=None):
        if item is None:
            return
        self.chosen = item.data(0, Qt.ItemDataRole.UserRole)
        self.lost, self.said = None, None
        self.save_notes()                         # las de la anterior; rehace el árbol
        self.last_name = title_of(self.current)
        self._send()
        self._show_summary()
        self._show_version()
        self._show_choices()
        self._show_details()
        self._show_comparison()

    def _archived_set(self, on):
        self.show_archived = on
        self._show_tree()

    # - qué se puede hacer -
    def reasons(self):
        """``{acción: None si se puede, o por qué no}``. Las que no vienen a cuento no están."""
        m, store = self.current, models().store
        if m is None:
            return {}
        out = {"export": None}
        if m["kind"] == api.OWN and m["state"] != api.ACTIVE:
            out["activate"] = None if evaluations.measured(m) else evaluations.why_not(m) \
                if m["metrics"] else api.LocalizedMessage(
                    "To activate it, evaluate it first with Foundation Evaluation.")
        if m["kind"] == api.OWN and m["state"] == api.ACTIVE and store.before(m["id"]) is not None:
            out["back"] = None
        out["restore" if m["state"] == api.ARCHIVED else "archive"] = None
        try:
            out["delete"] = store.why_kept(m["id"])
        except api.StoreError as e:
            out["delete"] = e
        return out

    def _show_version(self):
        m, can = self.current, self.reasons()
        for key, b in self.buttons.items():
            b.setVisible(key in can and can[key] is None)
        self.why_note.setText("<br>".join(
            "<span style='color:%s'>%s</span>" % (GREY, esc(msg_text(w)))
            for w in can.values() if w is not None))
        self.why_note.setVisible(any(w is not None for w in can.values()))
        if m is None:
            self.state_note.setText(esc(tr("Choose a model in the list.")))
            return
        lines = ["<b>%s</b>" % esc(title_of(m)), "<span style='color:%s'>%s</span>" % (
            STATE_COLORS[m["state"]], esc(tr(STATE_LABELS[m["state"]])))]
        if m["state"] == api.ARCHIVED:
            lines.append(esc(tr("The other widgets do not offer it in their lists.")))
        old = models().store.before(m["id"])
        if old is not None:
            lines.append(esc(tr("Before it, version {} was active.").format(old["number"])))
        if self.sent == (None,):
            lines.append(esc(tr("This add-on cannot use {} yet.").format(title_of(m))))
        if self.said is not None:
            lines.append("<span style='color:%s'>%s</span>" % (GREEN, esc(msg_text(self.said))))
        self.state_note.setText("<br>".join(lines))

    def _do(self, call, said=None):
        """Un cambio en el almacén: si no se puede, se dice, y los demás widgets lo ven al momento."""
        self.clear_notes()
        done = True
        try:
            call()
        except (LocalizedError, OSError) as e:
            self.problem(e)
            done = False
        self.said = said if done else None
        bus.changed.emit()
        return done

    def activate(self):
        version = self.chosen
        self._do(lambda: models().store.set_state(version, api.ACTIVE))

    def archive(self):
        version = self.chosen
        self._do(lambda: models().store.set_state(version, api.ARCHIVED))

    def restore(self):
        """Una base vuelve a estar activa; una propia, validada o en borrador."""
        m = self.current
        state = api.ACTIVE if m["kind"] == api.BASE else \
            api.VALIDATED if evaluations.measured(m) else api.DRAFT
        self._do(lambda: models().store.set_state(m["id"], state))

    def go_back(self):
        version, back = self.chosen, []
        if self._do(lambda: back.append(models().store.go_back(version))):
            self.chosen = back[0]["id"]
            self.refresh()

    # - borrar -
    def delete_text(self, m):
        """Lo que se pierde al borrar una versión."""
        entry = models().catalog.of_origin(m["origin"]) if m["origin"] else None
        own = self.usage.get(m["id"], {})
        lines = [tr("{} is deleted from this computer. This cannot be undone.").format(title_of(m)),
                 tr("It frees {}.").format(size(own.get("own", 0)))]
        if own.get("total", 0) > own.get("own", 0):
            lines[-1] += " " + tr("The other {} are also used by other versions, and stay.").format(
                size(own["total"] - own["own"]))
        n = len(m["metrics"])
        if n or m["notes"]:
            lines.append(say("Its {} evaluations and its notes are lost.", n) if n else
                         tr("Its notes are lost."))
        children = lineage.dependants(self.manifests.values(), m["id"])[1]
        if children:
            lines.append(tr("These versions come from it. They keep working, but they lose their "
                            "history: {}").format(", ".join(map(title_of, children))))
        if m["kind"] == api.BASE and m["origin"]:
            lines.append(tr("To use it again you will have to download it ({}).").format(
                size(entry.size if entry is not None and entry.files else own.get("total", 0))))
        else:
            lines.append(tr("There is no other copy: export it first if you may need it."))
        lines.append(tr("The workflows that use it will say that it is missing."))
        return "\n\n".join(lines)

    def delete(self):
        m = self.current
        box = QMessageBox(QMessageBox.Icon.Warning, tr("Delete {}").format(title_of(m)),
                          self.delete_text(m), parent=self)
        yes = box.addButton(tr("Delete"), QMessageBox.ButtonRole.DestructiveRole)
        archive = box.addButton(tr("Archive it instead"), QMessageBox.ButtonRole.ActionRole) \
            if m["state"] != api.ARCHIVED else None
        export = box.addButton(tr("Export it first…"), QMessageBox.ButtonRole.ActionRole)
        box.setDefaultButton(box.addButton(tr("Cancel"), QMessageBox.ButtonRole.RejectRole))
        box.exec()
        clicked = box.clickedButton()
        if clicked is yes:
            self.really_delete(m)
        elif clicked is export:
            self.export()
        elif archive is not None and clicked is archive:
            self.archive()

    def really_delete(self, m):
        freed = []
        self.save_notes()
        self.note_of = None
        if self._do(lambda: freed.append(models().store.delete(m["id"], weights=True))):
            up = next((v for v in (m["parent"], m["base"]) if v in self.manifests), None)
            self.chosen, self.lost, self.saved_model = up, None, None
            self.said = api.LocalizedMessage("{} has been deleted: {} freed.", title_of(m),
                                             size(freed[0]))
            self.refresh()

    # - ficheros -
    def busy(self, value):
        self.stop_button.setVisible(value)
        self.import_button.setVisible(not value)
        self.buttons["export"].setEnabled(not value)

    def stop(self):
        self.halt()
        self.file_note.setText(esc(tr("Stopped: nothing has been saved.")))

    def export(self):
        m = self.current
        base = self.manifests.get(m["base"]) if m["base"] else None
        dialog = ExportDialog(m, base, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("Export {}").format(title_of(m)),
            os.path.join(os.path.expanduser("~"), "%s-v%d%s" % (
                m["model"], m["number"], api.EXTENSION)), "%s (*%s)" % (
                    tr("Exported models"), api.EXTENSION))
        if path:
            self.export_to(path, dialog.check.isChecked())

    def export_to(self, path, with_base=True):
        self.clear_notes()
        self.file_note.setText(esc(tr("Exporting…")))
        self.launch(_export, self.chosen, path, with_base)

    def import_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Import a model…"), os.path.expanduser("~"), "%s (*%s *.zip)" % (
                tr("Exported models"), api.EXTENSION))
        if path:
            self.import_from(path)

    def import_from(self, path):
        self.clear_notes()
        self.importing = path
        self.file_note.setText(esc(tr("Checking and importing…")))
        self.launch(_import, path)

    def on_exception(self, ex):
        if isinstance(ex, api.LicenceError):
            self._over()
            self.file_note.setText("")
            self._later(lambda: self._ask(ex.licence))
            return
        super().on_exception(ex)

    def _ask(self, licence):
        """Importar pide aceptar las mismas condiciones que descargar."""
        entry = next((e for e in models().catalog if e.licence_record() == licence), None)
        if ask_licence(entry or _Terms(licence), self):
            self.import_from(self.importing)
        else:
            self.file_note.setText(esc(tr("It has not been imported: its terms of use have not been "
                                          "accepted.")))

    def failed(self):
        self.file_note.setText("")

    def completed(self, result):
        kind, value = result
        if kind == "exported":
            self.file_note.setText(esc(tr("Exported.")))
            if value:
                self.show_localized(self.Warning.note, value[0])
            return
        m, already = value
        self.chosen, self.given = m["id"], None
        self.file_note.setText(esc(tr("{} was already here.") if already else tr(
            "{} has been imported.")).format(esc(title_of(m))))
        if m["metrics"] and not already:
            self.say(self.Information.note, "Its evaluations come from the file: they were not "
                                            "measured on this computer.")
        bus.changed.emit()

    # - ficha -
    def _show_details(self):
        m = self.current
        self.notes.setVisible(m is not None)
        self.notes_label.setVisible(m is not None)
        history = ((m or {}).get("training") or {}).get("history")
        self.curve_frame.setVisible(bool(history))
        if history:
            draw(self.curve, history, m["training"].get("best"), brief=True)
        if m is None:
            show(self.details, "")
            self.note_of = None
            return
        if self.note_of != m["id"] or not self._write.isActive() and not self.notes.hasFocus():
            self.note_of = m["id"]
            if self.notes.toPlainText() != m["notes"]:
                with QSignalBlocker(self.notes):
                    self.notes.setPlainText(m["notes"])
        show(self.details, self.details_html(m))

    def details_html(self, m):
        ref = api.ModelRef.of_manifest(m, models().catalog)
        origin = m["origin"] or {}
        entry = models().catalog.of_origin(origin) if origin else None
        lines = ["<b>%s</b> · %s" % (esc(title_of(m)), licence_line(ref) if ref is not None else
                                     "%s %s" % (chip(m["licence"]["restricted"]), esc(
                                         m["licence"].get("name") or m["licence"]["id"])))]
        if m["forbids"]:
            lines.append("<span style='color:%s'>%s</span>" % (LIMITED, esc(tr(
                "Its licence forbids {}.").format(forbids_of(m["forbids"])))))
        facts = []
        data = tr(DATA_LABELS[ref.data]) if ref is not None else ""
        facts.append(": ".join(v for v in (data, tasks_of(m)) if v))
        if origin.get("repo"):
            facts.append(tr("From {}, commit {}").format(origin["repo"],
                                                         str(origin.get("commit") or "?")[:12]))
        for key, text in (("base", "It tunes {}"), ("parent", "It comes from {}")):
            if m[key]:
                up = self.manifests.get(m[key])
                facts.append(tr(text).format(title_of(up) if up else tr("a version that is no "
                                                                        "longer here")))
        if m["imported"]:
            facts.append(tr("Imported from a file on {}").format(day(m["created"])))
        lines.append("<br>".join(esc(f) for f in facts))
        if entry is not None and entry.trained_on:
            lines.append("<span style='color:%s'>%s</span> %s" % (
                GREY, esc(tr("Trained on:")), esc(localized(entry.trained_on))))
        needs, come = lineage.dependants(self.manifests.values(), m["id"])
        if needs or come:
            lines.append(esc(tr("Versions that come from it: {}").format(
                ", ".join(map(title_of, needs + come)))))
        elif m["kind"] == api.BASE:
            lines.append("<span style='color:%s'>%s</span>" % (GREY, esc(tr(
                "None of your versions comes from it yet."))))
        made = [r for r in lineage.compare(m, m) if r.name == "Seed"
                or not r.fixed and r.group != "What it does" and r.name not in SILENT
                and (r.name != "fingerprint" or not m["training"])]
        if made:
            lines.append("<br>".join("<span style='color:%s'>%s:</span> %s" % (
                GREY, esc(tr(g)), esc(", ".join("%s = %s" % (
                    self._row_name(r), self._value(r, r.left)) for r in made if r.group == g)))
                for g in dict.fromkeys(r.group for r in made)))
        if m["training"]:
            lines.append(esc(learnt(m["training"])))
        reports = evaluations.read(m)
        lines.append("<b>%s</b>" % esc(tr("Evaluations")))
        if reports:
            lines += [report_html(r) for r in reversed(reports[-20:])]
        else:
            lines.append(esc(tr("Not evaluated yet. Foundation Evaluation measures it with your "
                                "data and can save the result here.")))
        return "<br><br>".join(lines)

    def save_notes(self):
        """Guarda lo escrito, en la versión para la que se escribió."""
        self._write.stop()
        m = self.manifests.get(self.note_of)
        written = self.notes.toPlainText()
        if m is None or written == m["notes"]:
            return
        try:
            self.manifests[m["id"]] = models().store.annotate(m["id"], written)
        except (LocalizedError, OSError) as e:
            self.problem(e)
            return
        bus.changed.emit()

    # - comparar -
    def _show_choices(self):
        others = sorted((m for m in self.manifests.values() if m["id"] != self.chosen),
                        key=self._closeness)
        if self.other_version not in {m["id"] for m in others}:
            self.other_version = others[0]["id"] if others else None
        with QSignalBlocker(self.other):
            self.other.clear()
            for m in others:
                self.other.addItem(title_of(m), m["id"])
            self.other.setCurrentIndex(self.other.findData(self.other_version))
        self.other.setEnabled(bool(others))

    def _closeness(self, m):
        """Primero las de su familia, y después las que hacen lo mismo."""
        me = self.current
        if me is None:
            return 3, m["name"].lower(), m["number"]
        near = 0 if m["model"] == me["model"] or m["id"] in (me["parent"], me["base"]) else \
            1 if set(m["tasks"]) & set(me["tasks"]) else 2
        return near, m["name"].lower(), -m["number"]

    def _other_picked(self, i):
        self.other_version = self.other.itemData(i)
        self._show_comparison()

    def _different_set(self, on):
        self.only_different = on
        self._show_comparison()

    @staticmethod
    def _row_name(r):
        return tr(r.name) if r.fixed else name_of(r.group, r.name)

    def _value(self, r, v):
        if v is None:
            return "–"
        if r.fixed:
            if r.name == "Kind":
                return tr("Downloaded" if v == api.BASE else "Your own")
            if r.name in ("Base model", "Comes from"):
                return title_of(self.manifests[v]) if v in self.manifests else tr("No longer here")
            if r.name == "Size":
                return size(v)
            if r.name == "Tasks":
                return tasks_of({"tasks": v})
            if r.name == "Forbids":
                return forbids_of(v.split(", "))
            if r.name == "Exact commit":
                return str(v)[:12]
        else:
            said = value_of(r.name, v)
            if said is not None:
                return said
        if isinstance(v, bool):
            return tr("Yes") if v else tr("No")
        if isinstance(v, float):
            return short(v)
        text = str(v)
        return text[:12] + "…" if len(text) == 64 and " " not in text else text[:80]

    def comparison_html(self, a, b):
        names = [title_of(a), title_of(b)]
        rows, colors, group = [], {}, None
        same = 0
        for r in lineage.compare(a, b):
            if not r.fixed and r.name in SILENT:
                continue
            if r.same and self.only_different:
                same += 1
                continue
            if r.group != group:
                group = r.group
                colors[len(rows), 0] = BLUE
                rows.append([tr(group), "", ""])
            if not r.same:
                colors[len(rows), 1] = colors[len(rows), 2] = ORANGE
            rows.append([self._row_name(r), self._value(r, r.left), self._value(r, r.right)])
        out = [table([""] + names, rows, colors)] if rows else [
            esc(tr("Everything known about them is the same."))]
        if same:
            out.append("<span style='color:%s'>%s</span>" % (GREY, esc(say(
                "{} more details are the same.", same))))
        out.append("<b>%s</b>" % esc(tr("Evaluations")))
        left, right = evaluations.read(a), evaluations.read(b)
        both, why = evaluations.pairs(left, right)
        for x, y in both:
            out.append(self._pair_html(x, y, names))
        if why is not None:
            out.append("<span style='color:%s'>%s</span>" % (ORANGE, esc(tr(NOT_COMPARABLE[why]))))
        missing = [n for n, r in zip(names, (left, right)) if not r]
        if missing:
            out.append(esc(tr("Not evaluated yet: {}").format(", ".join(missing))))
        if not both:
            # cada una en su sitio y con su referencia: juntas parecerían comparables
            for n, r in zip(names, (left, right)):
                if r:
                    out.append("<b>%s</b><br>%s" % (esc(n), report_html(r[-1])))
        return "<br><br>".join(out)

    @staticmethod
    def _pair_html(x, y, names):
        keys = [k for k in scores.METRICS if k in x.metrics and k in y.metrics]
        rows, colors = [], {}
        for i, k in enumerate(keys):
            rows.append([metric_title(k), metric_text(k, x.metrics[k]), metric_text(k, y.metrics[k])])
            if scores.METRICS[k][1] is not None and x.metrics[k] != y.metrics[k]:
                colors[i, 1 if scores.better(k, x.metrics[k], y.metrics[k]) > 0 else 2] = GREEN
        text = tr("Measured with the same data and the same cuts ({}).").format(
            tr("data {}").format(x.fingerprint[:8]))
        if x.imported or y.imported:
            text += " " + tr("Some of these figures are imported: they were not measured here.")
        return "%s<br>%s" % (esc(text), table([""] + names, rows, colors))

    def _show_comparison(self):
        a, b = self.current, self.manifests.get(self.other_version)
        if a is None or b is None:
            show(self.compared, esc(tr("To compare, there must be at least two models.")))
            return
        show(self.compared, self.comparison_html(a, b))

    # - espacio -
    def _tab_changed(self, i):
        if i == SPACE and self.stale:
            self._show_space()

    def _show_space(self):
        """El disco se mide aparte, y solo si se está mirando."""
        if self.stale and self.tabs.currentIndex() == SPACE and self.measure.task is None:
            self.stale = False
            self.measure.start(_measure)
        if self.space is None:
            self.space_note.setText(esc(tr("Measuring…")))
            for w in (self.weights_check, self.downloads_check, self.paused_check,
                      self.clean_button):
                w.setVisible(False)
            return
        usage, left, engines, jobs = self.space
        rows = [dict(key=v, name=title_of(self.manifests[v]), own=u["own"],
                     shared=u["total"] - u["own"], color=BLUE)
                for v, u in usage.items() if v in self.manifests]
        rows += [dict(key=k, name=tr("Engine for Python {}").format(_python(k)), own=n, shared=0,
                      color=GREY) for k, n in engines.items()]
        rows += [dict(key=j.key, name=tr("Training of {}, running" if j.running else
                                         "Training of {}, paused").format(j.info.get("name") or ""),
                      own=j.bytes, shared=0, color=ORANGE) for j in jobs]
        most = max([r["own"] for r in rows] + [1])
        for r in rows:
            r["most"] = most
        self.space_table.set_rows(sorted(rows, key=lambda r: -r["own"]))
        files = {f["sha256"]: f["size"] for m in self.manifests.values() for f in m["files"].values()}
        loose = (left["weights"] or 0) + left["downloads"] + left["busy"]
        lines = [tr("In all: {} of models, {} of engine and {} of leftovers.").format(
            size(sum(files.values())), size(sum(engines.values())), size(loose))]
        if engines:
            lines.append(tr("The engine is removed in Model Explorer."))
        paused = [j for j in jobs if not j.running]
        if jobs:
            lines.append(tr("Unfinished trainings: {}.").format(size(sum(j.bytes for j in jobs))))
        if left["busy"]:
            lines.append(tr("{} belong to a download or a calculation in progress: they are not "
                            "touched.").format(size(left["busy"])))
        if left["weights"] is None:
            lines.append(tr("Some versions cannot be read, so it is not known which weights are no "
                            "longer needed: none are deleted."))
        self.space_note.setText("<br>".join(esc(v) for v in lines))
        for c, n, text in (
                (self.weights_check, left["weights"], "Weights that no version uses: {}"),
                (self.downloads_check, left["downloads"],
                 "Interrupted downloads: {}. They would start again from the beginning"),
                (self.paused_check, sum(j.bytes for j in paused),
                 "Paused trainings: {}. What they have learnt is lost")):
            c.setText(tr(text).format(size(n or 0)))
            c.setVisible(bool(n))
            if not n:
                c.setChecked(False)
        self._clean_set()

    def _measured(self, result):
        self.space = result
        QTimer.singleShot(0, self._show_space)        # si ya está anticuada, la vuelve a medir

    def _clean_set(self):
        checks = self.weights_check, self.downloads_check, self.paused_check
        self.clean_button.setVisible(any(not c.isHidden() for c in checks))
        self.clean_button.setEnabled(any(c.isChecked() for c in checks))

    def clean(self):
        weights, downloads = self.weights_check.isChecked(), self.downloads_check.isChecked()
        paused = [j for j in self.space[3] if not j.running] if self.paused_check.isChecked() else []
        lines = [c.text() for c in (self.weights_check, self.downloads_check) if c.isChecked()]
        lines += [tr("The training of {}, at step {} of {}").format(
            j.info.get("name") or "", num(j.step, 0), num(j.steps, 0)) for j in paused]
        box = QMessageBox(QMessageBox.Icon.Warning, tr("Clean up"), "%s\n\n%s\n\n%s" % (
            tr("This is what is going to be deleted:"), "\n".join(lines),
            tr("None of your models or versions is touched. This cannot be undone.")), parent=self)
        yes = box.addButton(tr("Delete"), QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(box.addButton(tr("Cancel"), QMessageBox.ButtonRole.RejectRole))
        box.exec()
        if box.clickedButton() is yes:
            self.really_clean(weights, downloads, paused)

    def really_clean(self, weights, downloads, paused=()):
        """``paused``: los entrenamientos que se borran; uno que haya vuelto a andar, no."""
        def work():
            freed.append(models().store.clean(0 if downloads else None, weights))
            trainings = api.Trainings(models().store.root)
            freed[0] += sum(trainings.remove(j.key) for j in paused)
        freed = []
        self._do(work)
        self.stale = True
        self._show_space()
        if freed:
            self.say(self.Information.note, "{} freed.", size(freed[0]))

    # - salida -
    def _table(self):
        """Una fila por versión, para verlas o filtrarlas con otros widgets."""
        rows = list(self.manifests.values())
        pick = lambda values: DiscreteVariable("x", tuple(sorted(set(values)))).values
        when = TimeVariable("Date", have_date=1, have_time=1)
        states = tuple(STATE_LABELS[s] for s in api.STATES)
        measures = [k for k in scores.METRICS
                    if any(k in r.metrics for m in rows for r in [evaluations.latest(m)] if r)]
        attrs = [ContinuousVariable("Version", number_of_decimals=0), when,
                 ContinuousVariable("Size (MB)", number_of_decimals=1),
                 DiscreteVariable("State", states), DiscreteVariable("Kind", ("Downloaded", "Own")),
                 DiscreteVariable("Restricted", ("no", "yes")),
                 ContinuousVariable("Evaluations", number_of_decimals=0),
                 DiscreteVariable("Improves on the best reference", ("no", "not sure", "yes"))]
        attrs += [ContinuousVariable(scores.METRICS[k][0], number_of_decimals=4) for k in measures]
        licences = pick(str(m["licence"].get("name") or m["licence"]["id"]) for m in rows)
        metas = [StringVariable("Model"), DiscreteVariable("Licence", licences)] + [
            StringVariable("Tasks"), StringVariable("Comes from"), StringVariable("Notes"),
            StringVariable("Identifier")]
        x, texts = [], []
        for m in rows:
            last = evaluations.latest(m)
            up = self.manifests.get(m["parent"]) or self.manifests.get(m["base"])
            x.append([m["number"], _stamp(m["created"]),
                      self.usage.get(m["id"], {}).get("total", np.nan) / 1e6,
                      api.STATES.index(m["state"]), float(m["kind"] == api.OWN),
                      float(m["licence"]["restricted"]), len(evaluations.read(m)),
                      np.nan if last is None else float(last.beats) + last.sure] + [
                          np.nan if last is None else last.metrics.get(k, np.nan) for k in measures])
            texts.append([m["name"], float(licences.index(
                str(m["licence"].get("name") or m["licence"]["id"]))),
                          ", ".join(map(str, m["tasks"])), title_of(up) if up else "", m["notes"],
                          m["id"]])
        out = Table.from_numpy(
            Domain(attrs, None, metas), np.array(x, dtype=float).reshape(len(rows), len(attrs)),
            None, np.array(texts, dtype=object).reshape(len(rows), len(metas)))
        out.name = "Versions"
        return out

    # - cierre e informe -
    def retranslate_dynamic(self):
        self.show_all()

    def onDeleteWidget(self):
        bus.changed.disconnect(self.refresh)
        self.save_notes()
        self.measure.shutdown()
        super().onDeleteWidget()

    def send_report(self):
        rows = [[self.tree.headerItem().text(i) for i in range(7)]]

        def walk(item, depth):
            rows.append(["  " * depth + item.text(0)] + [item.text(i) for i in range(1, 7)])
            for i in range(item.childCount()):
                walk(item.child(i), depth + 1)
        for i in range(self.tree.topLevelItemCount()):
            walk(self.tree.topLevelItem(i), 0)
        self.report_name(tr("Models and versions"))
        self.report_raw(table(rows[0], rows[1:]))
        if self.current is not None:
            self.report_raw(self.details_html(self.current))


def _python(folder):
    """«cp311-macos-arm64» -> «3.11»."""
    digits = "".join(c for c in folder.split("-")[0] if c.isdigit())
    return "%s.%s" % (digits[0], digits[1:]) if len(digits) > 1 else folder


def _stamp(text):
    try:
        return datetime.fromisoformat(text).timestamp()
    except (TypeError, ValueError):
        return np.nan


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWModelRegistry).run()
