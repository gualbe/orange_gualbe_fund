# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Lo que comparten los widgets: avisos entre ellos, etiquetas y condiciones de uso."""
import os

from AnyQt.QtCore import QObject, Qt, QTimer, Signal
from AnyQt.QtWidgets import QDialog, QDialogButtonBox, QVBoxLayout

from orangewidget.utils.signals import PartialSummary, summarize

from .. import api
from ..forecaster import SeriesModel
from ..i18n import localized, tr
from ..runtime import models
from ._common import GREEN, ORANGE, Note, esc, size

DATA_LABELS = {api.TABLE: "Tables", api.SERIES: "Time series", api.IMAGE: "Images"}
TASK_LABELS = {api.CLASSIFICATION: "Classification", api.REGRESSION: "Regression",
               api.FORECAST: "Forecasting", api.EMBEDDING: "Representation",
               api.ZERO_SHOT: "Classification by name"}
FREE, LIMITED = GREEN, ORANGE
AREA_LABELS = {
    "general": "General", "health": "Health", "biology": "Biology",
    "chemistry": "Chemistry and materials", "finance": "Finance", "energy": "Energy",
    "climate": "Climate and Earth", "physics": "Physics and engineering", "commerce": "Commerce",
    "transport": "Transport", "computing": "Computing", "documents": "Law and documents"}
_SHORT_DATA = {api.SERIES: "Series"}
_SHORT_TASKS = {api.CLASSIFICATION: "Classif.", api.REGRESSION: "Regr.",
                api.FORECAST: "Forecast.", api.EMBEDDING: "Repr.", api.ZERO_SHOT: "By name"}


def works_text(works, short=False):
    """Para qué vale un modelo: «Tables: classification and regression». ``works``, como en
    ``Entry``. ``short`` abrevia lo justo para una columna: con dos tareas se leen las dos."""
    out = []
    for data, tasks in works:
        names = TASK_LABELS if not short or len(tasks) == 1 and tasks[0] != api.ZERO_SHOT \
            else _SHORT_TASKS
        names = [tr(names[t]).lower() for t in tasks]
        text = names[0]
        for n in names[1:]:
            text = tr("{} and {}").format(text, n) if n is names[-1] else text + ", " + n
        out.append("%s: %s" % (tr((_SHORT_DATA if short else {}).get(data, DATA_LABELS[data])),
                               text))
    return "; ".join(out)


def areas_text(areas):
    return ", ".join(tr(AREA_LABELS[a]) for a in areas)


WATCH = 1000                  # cada cuánto se mira si otra ventana ha cambiado algo (ms)


class StoreBus(QObject):
    """Avisa a los widgets abiertos de que han cambiado el motor o los modelos guardados.

    También si lo cambia otra Orange: mira la fecha de la carpeta de versiones, la de condiciones
    aceptadas y la de entrenamientos, que cambia con cada una que se escribe o se borra. Es una consulta mínima al disco, y
    funciona igual en todos los sistemas.
    """
    changed = Signal()

    def __init__(self):
        super().__init__()
        self._timer, self._users, self._seen = None, 0, None
        self.changed.connect(self._look)

    def watch(self):
        """La llama cada widget al abrirse; ``unwatch``, al cerrarse."""
        self._users += 1
        if self._timer is None:
            self._timer = QTimer(self)
            self._timer.timeout.connect(self._tick)
        if not self._timer.isActive():
            self._look()
            self._timer.start(WATCH)

    def unwatch(self):
        self._users = max(self._users - 1, 0)
        if not self._users and self._timer is not None:
            self._timer.stop()

    @staticmethod
    def _stamp():
        root, out = models().store.root, [models().store.root]
        for name in ("versions", "accepted", "trainings"):
            try:
                out.append(os.stat(os.path.join(root, name)).st_mtime_ns)
            except OSError:
                out.append(0)
        return out

    def _look(self):
        self._seen = self._stamp()

    def _tick(self):
        if self._stamp() != self._seen:
            self.changed.emit()


bus = StoreBus()


@summarize.register(api.ModelRef)
def _(value):
    return PartialSummary(value.name, value.name)


@summarize.register(api.Design)
def _(value):
    return PartialSummary(value.name, value.name)


@summarize.register(SeriesModel)
def _(value):                     # Timeseries no lo da para sus modelos, y Orange lo echa en falta
    return PartialSummary(str(value), str(value))


def chip(restricted, text=None):
    """La etiqueta de la licencia, siempre del mismo color."""
    return "<span style='background-color:%s; color:white'>&nbsp;%s&nbsp;</span>" % (
        LIMITED if restricted else FREE,
        esc(text or tr("Research only" if restricted else "Free to use")))


def licence_line(ref):
    """Etiqueta y nombre de la licencia de un modelo, con enlace a su página."""
    name = esc(ref.licence)
    if ref.page.startswith("https://"):
        name = "<a href='%s'>%s</a>" % (esc(ref.page), name)
    return "%s %s" % (chip(ref.restricted), name)


class LicenceDialog(QDialog):
    """Enseña las condiciones de un modelo restringido. Solo el botón las acepta."""

    def __init__(self, entry, parent=None, download=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Terms of use of {}").format(entry.name))
        lic = entry.licence
        text = "<b>%s</b><br>%s<br><br>%s" % (
            esc(entry.name), chip(True), esc(localized(lic.summary) if lic.summary else tr(
                "Its licence is not one of the usual free ones: read it before using the model.")))
        text += "<br><br><a href='%s'>%s</a>" % (
            esc(lic.url), esc(tr("Read the whole text: {}").format(lic.name)))
        if entry.access == api.LOGIN:
            text += "<br><br>" + esc(tr(
                "Its authors also ask you to sign in on their website and accept the licence "
                "there. Their own library opens your browser; this add-on neither sees nor keeps "
                "your password."))
        if download:
            text += "<br><br>" + esc(tr("If you accept them, it downloads {}.").format(
                size(download)))
        note = Note(text)
        note.setMinimumWidth(460)
        self.buttons = QDialogButtonBox()
        self.accept_button = self.buttons.addButton(
            tr("I accept these terms"), QDialogButtonBox.ButtonRole.AcceptRole)
        cancel = self.buttons.addButton(tr("Cancel"), QDialogButtonBox.ButtonRole.RejectRole)
        for b in (self.accept_button, cancel):          # que Intro no acepte por nadie
            b.setAutoDefault(False)
            b.setDefault(False)
        cancel.setFocus()
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(note)
        lay.addWidget(self.buttons)
        self.setWindowModality(Qt.WindowModality.WindowModal)


def ask_licence(entry, parent=None, download=None):
    """``True`` si las condiciones de un modelo están aceptadas; si no lo están, las enseña, con lo
    que se va a descargar (``download``, en bytes)."""
    record, store = entry.licence_record(), models().store
    if store.is_accepted(record):
        return True
    if LicenceDialog(entry, parent, download).exec() != QDialog.DialogCode.Accepted:
        return False
    store.accept(record)
    bus.changed.emit()
    return True
