# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""La caja que dice qué falta para usar un modelo y lo hace con un botón.

Es lo único de la interfaz que instala o descarga, y solo cuando se pulsa.
"""
import time

from AnyQt.QtCore import QObject, Signal
from AnyQt.QtWidgets import (QHBoxLayout, QMessageBox, QProgressBar, QPushButton, QVBoxLayout,
                             QWidget)

from .. import api
from ..core.cancel import Cancelled
from ..i18n import LocalizedError, msg_text, tr
from ..runtime import models
from ._base import readable
from ._common import ORANGE, RED, Note, esc, size
from ._concurrent import ReleasingConcurrentMixin
from ._shared import ask_licence, bus


class Job(QObject, ReleasingConcurrentMixin):
    """Una tarea en segundo plano aparte de la del widget: una descarga no para un cálculo."""

    def __init__(self, parent, done, failed, partial=None):
        QObject.__init__(self, parent)
        ReleasingConcurrentMixin.__init__(self)
        self._done, self._failed, self._partial = done, failed, partial

    # lo que Orange espera de un widget
    def progressBarInit(self):
        pass

    progressBarFinished = progressBarInit

    def progressBarSet(self, value):
        pass

    setStatusMessage = setInvalidated = progressBarSet

    def on_done(self, result):
        self._done(result)

    def on_exception(self, ex):
        if not isinstance(ex, Cancelled):
            self._failed(ex)

    def on_partial_result(self, result):
        if self._partial is not None:
            self._partial(result)


def _prepare(what, state):
    """En otro hilo: hace lo que falta y cuenta cómo va, como mucho diez veces por segundo."""
    last = [0.]

    def progress(stage, done, total):
        now = time.monotonic()
        if now - last[0] > .1 or total and done >= total:
            last[0] = now
            state.set_partial_result((stage, done, total, now))
    return api.prepare(models(), what, progress, state.is_interruption_requested)


def _describe(repo, state):
    return models().describe(repo, state.is_interruption_requested)


# Cuánto más grande que lo que decía la lista tiene que ser un modelo para volver a preguntar
MORE, MUCH = 1.1, 10 * 10 ** 6


class ReadyBox(QWidget):
    """``look(ref)`` enseña lo que falta; si no falta nada, desaparece.

    Con ``use``, es la de Model Explorer: una para cada modelo, que sigue trabajando aunque se esté
    viendo otro (``away``); los botones los pone el widget, y sirve también una fila de la búsqueda
    (``listed``), de la que pide la ficha al pulsar.
    """
    done = Signal()                 # ya se puede usar
    shown = Signal()                # ha cambiado lo que enseña
    described = Signal(object)      # ha llegado la ficha de una fila

    def __init__(self, parent=None, use=False):
        super().__init__(parent)
        self.ref = self.entry = self.listed = self.what = self.failure = None
        self.wanted = self.paused = False
        self.use, self.away, self.unseen = use, False, False
        self.asking = None          # "size" o "terms": espera otro clic, y por qué
        self.said = None            # los bytes que decía la lista
        self._place = self._start = None
        self.note, self.bar = Note(), QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setMaximumHeight(10)
        self.progress = Note()
        self.go_button, self.stop_button = QPushButton(), QPushButton()
        for b, call in ((self.go_button, self.go), (self.stop_button, self.stop)):
            b.setAutoDefault(False)
            b.clicked.connect(call)
        row = QHBoxLayout()
        row.addWidget(self.go_button, 1)
        row.addWidget(self.stop_button, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.note)
        lay.addWidget(self.bar)
        lay.addWidget(self.progress)
        lay.addLayout(row)
        self.job = Job(self, self._finished, self._failed, self._moved)
        self.finder = Job(self, self._found, self._failed)
        bus.changed.connect(self.refresh)
        self.hide()

    @property
    def working(self):
        return self.job.task is not None or self.finder.task is not None

    @property
    def ready(self):
        return self.what is not None and self.what.ready

    @property
    def can_go(self):
        what = self.what
        return not self.working and what is not None and not what.ready and not what.problem \
            and what.fits

    @property
    def percent(self):
        """Por dónde va la descarga, o ``None`` si aún no se sabe."""
        if self._place is None or not self._place[2] or self._place[2] <= 1:
            return None
        return int(100 * self._place[1] / self._place[2])

    @property
    def title(self):
        return self.entry.name if self.entry is not None else self.listed["repo"].split("/")[1]

    def look(self, ref=None, entry=None, listed=None):
        """Mira qué falta para usar un modelo (o el motor solo, sin ninguno). ``bool``: si está."""
        if self.use and self.working:           # es la de este modelo: ya sabe lo que hace
            self.show_state()
            return False
        if not self.use and (ref, entry) != (self.ref, self.entry):
            self.stop()
            self.paused, self.failure = False, None
        self.ref, self.entry, self.listed, self.wanted = ref, entry, listed, True
        return self.refresh()

    def clear(self):
        self.stop()
        self.wanted, self.what, self.ref, self.entry = False, None, None, None
        self.hide()

    def refresh(self):
        if not self.wanted or self.working:
            return self.ready
        before = self.ready
        try:
            self.what = api.pending(models(), self.ref, self.entry, self.listed)
        except (LocalizedError, OSError) as e:
            self.what = api.Pending(problem=e)
        self.show_state()
        if self.ready and not before:
            self.done.emit()
        return self.ready

    # -- hacerlo -------------------------------------------------------------------------

    def go(self):
        """El clic: pide aceptar las condiciones, si hace falta, y empieza."""
        if self.working or self.what is None:
            return
        self.refresh()
        if self.ready or self.what.problem:
            return
        if self.what.listed is None:
            self._begin()
            return
        self.said = self.what.sizes["model"]
        self.paused, self.failure, self._place, self._start = False, None, None, None
        self.finder.start(_describe, self.listed["repo"])
        self.show_state()

    def _found(self, entry):
        """Ha llegado la ficha de una fila: sigue, salvo que haya algo que el usuario no sabía."""
        self.entry = entry
        self.refresh()
        self.described.emit(entry)
        what = self.what
        if self.ready:
            bus.changed.emit()
            return
        if not what.problem and what.fits:
            need = what.sizes.get("model", 0)
            if what.accept:                         # las condiciones dicen también el tamaño
                self.asking = "terms" if self.away else None
            elif self.said is None or need > max(MORE * self.said, self.said + MUCH):
                self.asking = "size"
            if self.asking is None:
                self._begin()
                return
        self.unseen = self.away
        self.show_state()

    def _begin(self):
        what = self.what
        self.asking = None
        if what.entry is not None and not ask_licence(what.entry, self.window(), what.download):
            self.show_state()
            return
        self.paused, self.failure, self._place, self._start = False, None, None, None
        self.job.start(_prepare, what)
        self.show_state()

    def stop(self):
        if self.working:
            self.job.cancel()
            self.finder.cancel()
            self.paused = True
            self.show_state()

    def _moved(self, place):
        stage, done, total, now = place
        if self._start is None or self._start[0] != stage or done < self._start[1]:
            self._start = stage, done, now
        before, self._place = self.percent, place
        self._show_progress()
        if self.percent != before:
            self.shown.emit()

    def _finished(self, _):
        self.paused = False
        self._after()

    def _failed(self, error):
        if not isinstance(error, (LocalizedError, OSError)):
            self.show_state()
            raise error
        self.failure, self.unseen = readable(error), self.away
        self._after()

    def _after(self):
        self.refresh()
        self.show_state()
        bus.changed.emit()

    def shutdown(self):
        try:
            bus.changed.disconnect(self.refresh)
        except (TypeError, RuntimeError):
            pass
        self.wanted = False
        self.job.shutdown()
        self.finder.shutdown()

    # -- enseñarlo -----------------------------------------------------------------------

    def retranslate(self):
        if self.wanted:
            self.show_state()

    def show_state(self):
        working, what = self.working, self.what
        self.setVisible(working or what is not None and not what.ready)
        if what is None:
            self.shown.emit()
            return
        self.bar.setVisible(working)
        self.progress.setVisible(working)
        self.stop_button.setVisible(working and not self.use)
        self.stop_button.setText(tr("Pause"))
        self.go_button.setVisible(self.can_go and not self.use)
        self.go_button.setText(self.verb())
        self.note.setText(self._story())
        if working:
            self._show_progress()
        self.shown.emit()

    def verb(self):
        what = self.what
        if self.paused:
            return tr("Resume")
        if what.repair:
            return tr("Repair the engine")
        if what.entry is None and what.listed is None:
            return tr("Install the engine")
        if what.login:
            return tr("Install and sign in…" if what.install else "Sign in and download…")
        if self.use:
            return tr("Download and use")
        return tr("Install and download" if what.install else "Download the model")

    def _story(self):
        what = self.what
        if what.problem:
            return "<span style='color:%s'>%s</span>" % (RED, esc(msg_text(what.problem)))
        lines = []
        if self.failure is not None:
            lines.append("<span style='color:%s'>%s</span>" % (RED, esc(msg_text(self.failure))))
        if what.repair:
            lines.append(tr("The engine is damaged. Repairing it downloads only what is wrong."))
        elif what.install:
            down, on_disk = what.sizes["engine"]
            lines.append(tr("The engine is missing: the libraries that run the models, apart from "
                            "Orange. It downloads {} and takes {}.").format(
                                size(down), size(on_disk)))
        if what.entry is not None or what.listed is not None:
            name = "<b>%s</b>" % esc(self.title if self.use else what.entry.name)
            left = what.sizes["model"]
            if left is None:
                lines.append(tr("{} is not on this computer. The list does not say how much it "
                                "downloads: you will see it before it starts.").format(name))
            else:
                lines.append(tr("{} is not on this computer: it downloads {}.").format(
                    name, size(left) if what.entry is not None else tr("about {}").format(
                        size(left))))
            if self.asking == "size":
                lines.append("<span style='color:%s'>%s</span>" % (ORANGE, (
                    tr("The list did not say its size. If you agree, press the button again.")
                    if self.said is None else
                    tr("It is bigger than the list said ({}). If you agree, press the button "
                       "again.").format(size(self.said)))))
            if what.login:
                lines.append(tr("Your browser will open the website of its authors: sign in there "
                                "and accept the licence."))
            elif what.accept:
                lines.append(tr("It has terms of use: you will see them before downloading."))
        if what.fits:
            lines.append(tr("Free space: {}.").format(size(what.free)))
        else:
            lines.append("<span style='color:%s'>%s</span>" % (RED, tr(
                "There is not enough free space: {} are needed and there are {}.").format(
                    size(what.space), size(what.free))))
        return "<br>".join(lines)

    def _show_progress(self):
        if self._place is None:
            self.bar.setRange(0, 0)
            self.progress.setText(tr("Asking for its description…" if self.finder.task is not None
                                     else "Starting…"))
            return
        stage, done, total, now = self._place
        text = tr(stage)
        if total and total > 1:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(1000 * done / total))
            text += " · " + tr("{} of {}").format(size(done), size(total))
            _, first, since = self._start
            if now - since > 3 and done > first:
                left = (total - done) * (now - since) / (done - first)
                text += " · " + (tr("less than a minute left") if left < 60 else
                                 tr("about {} min left").format(round(left / 60)))
        else:
            self.bar.setRange(0, 0)
        self.progress.setText(esc(text))


class EngineBox(QWidget):
    """El motor: si está, cuánto ocupa, y repararlo o borrarlo."""

    def __init__(self, owner):
        super().__init__()
        self.owner, self.message = owner, None
        self.note = Note()
        self.ready = ReadyBox(self)
        self.check_button, self.remove_button = QPushButton(), QPushButton()
        row = QHBoxLayout()
        for b, call in ((self.check_button, self.check), (self.remove_button, self.remove)):
            b.setAutoDefault(False)
            b.clicked.connect(call)
            row.addWidget(b)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.note)
        lay.addWidget(self.ready)
        lay.addLayout(row)
        self.job = Job(self, self._over, self._wrong)
        bus.changed.connect(self.show_state)
        self.ready.look()
        self.show_state()

    def check(self):
        """Comprueba el motor y repone lo que esté mal. Solo usa la red si hay algo mal."""
        def work(state):
            stop, m = state.is_interruption_requested, models()
            wrong = []
            for part in m.engine.parts:
                if m.engine.status(part) in (api.READY, api.DAMAGED):
                    m.client.close()
                    wrong += m.engine.repair(part, m.http, should_stop=stop)
            return ("The engine is fine.", ()) if not wrong else (
                "Repaired: {} packages.", (len(wrong),))
        self.message = "Checking the engine…", ()
        self.job.start(work)
        self.show_state()

    def remove(self):
        box = QMessageBox(QMessageBox.Icon.Question, tr("Delete the engine"), tr(
            "The engine is deleted from this computer, for this version of Python. The models "
            "stay, but they cannot be used until you install it again."), parent=self.window())
        yes = box.addButton(tr("Delete"), QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(box.addButton(tr("Cancel"), QMessageBox.ButtonRole.RejectRole))
        box.exec()
        if box.clickedButton() is yes:
            self.really_remove()

    def really_remove(self):
        def work(state):
            models().client.close()
            models().engine.remove()
            return None
        self.message = "Deleting the engine…", ()
        self.job.start(work)
        self.show_state()

    def _over(self, message):
        self.message = message
        bus.changed.emit()

    def _wrong(self, error):
        if not isinstance(error, (LocalizedError, OSError)):
            self.message = None
            self.show_state()
            raise error
        self.message = readable(error)
        bus.changed.emit()

    def show_state(self):
        engine = models().engine
        state, busy = engine.status(), self.job.task is not None
        here = state == api.READY
        self.ready.setVisible(not busy and not here)
        for b in (self.check_button, self.remove_button):
            b.setVisible(here or busy)
            b.setEnabled(not busy)
        self.check_button.setText(tr("Check and repair"))
        self.remove_button.setText(tr("Delete…"))
        lines = []
        if here:
            parts = [p for p in engine.parts if engine.status(p) == api.READY]
            lines.append(tr("Installed. It takes {}.").format(size(sum(
                engine.plan(p).installed for p in parts))))
        if self.message is not None:
            m = self.message
            lines.append(esc(tr(m[0]).format(*m[1])) if isinstance(m, tuple) else
                         "<span style='color:%s'>%s</span>" % (RED, esc(msg_text(m))))
        self.note.setText("<br>".join(lines))
        self.note.setVisible(bool(lines))

    def retranslate(self):
        self.ready.retranslate()
        self.show_state()

    def shutdown(self):
        try:
            bus.changed.disconnect(self.show_state)
        except (TypeError, RuntimeError):
            pass
        self.ready.shutdown()
        self.job.shutdown()
