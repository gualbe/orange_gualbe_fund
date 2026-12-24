# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Lo común de los widgets: preparar el motor y el modelo, condiciones de uso y elegir modelo."""
import time

import _qt
from _util import check, fin
from _modelos import espacio, ref, usa

from AnyQt.QtWidgets import QDialog

from orangecontrib.orange_gualbe_fund import api, i18n
from orangecontrib.orange_gualbe_fund.widgets import _shared
from orangecontrib.orange_gualbe_fund.widgets._model import ModelBox
from orangecontrib.orange_gualbe_fund.widgets._ready import EngineBox, ReadyBox


def hasta(condicion, segundos=20):
    t = time.monotonic()
    while not condicion() and time.monotonic() - t < segundos:
        _qt.app.processEvents()
        time.sleep(.003)
    return condicion()


def quieta(caja):
    return hasta(lambda: not caja.working)


def visible(w):
    return not w.isHidden()


def preparar():
    m = usa(motor=api.MISSING)
    caja, listos = ReadyBox(), []
    caja.done.connect(lambda: listos.append(1))
    check(not caja.look(ref(m, "tabiclv2")) and visible(caja), "falta el motor y el modelo")
    texto = caja.note.text()
    check("200 MB" in texto and "800 MB" in texto and "225 MB" in texto and "Free space" in texto,
          "antes de empezar dice lo que baja, lo que ocupa y el espacio libre")
    check(not m.engine.llamadas and not m.bajadas, "mirar no instala ni descarga nada")
    check(caja.go_button.text() == "Install and download", "un botón para todo")
    m.pausa = 300
    caja.go()
    hasta(lambda: "0 MB of" in caja.progress.text() or "of 300 MB" in caja.progress.text())
    check(caja.working and visible(caja.bar) and "300 MB" in caja.progress.text(),
          "progreso: %s" % caja.progress.text())
    caja.stop()
    check(quieta(caja) and caja.paused and caja.go_button.text() == "Resume", "pausa")
    check(m.engine.estado["base"] == api.READY and not caja.ready, "lo hecho queda hecho")
    m.pausa = 0
    caja.go()
    check(quieta(caja) and hasta(lambda: caja.ready) and not visible(caja) and listos == [1],
          "reanudar acaba, y la caja desaparece")
    check(m.engine.llamadas == [("install", "base")], "sin instalar dos veces")

    # sin espacio
    m = usa(motor=api.MISSING)
    deshaz = espacio(10 ** 9)
    caja.look(ref(m, "tabiclv2"))
    check("not enough free space" in caja.note.text() and not visible(caja.go_button),
          "sin espacio lo dice y no deja empezar")
    deshaz()

    # sin red
    def corta(*_, **__):
        raise api.Unreachable("huggingface.co")
    m.engine.install = corta
    caja.refresh()
    caja.go()
    check(quieta(caja) and hasta(lambda: caja.failure is not None) and visible(caja.go_button) and
          caja.note.text().count("<span") == 1, "un fallo se enseña y deja volver a intentarlo")

    # dañado
    m = usa("tabiclv2", motor=api.DAMAGED)
    caja.look(ref(m, "tabiclv2"))
    check(caja.go_button.text() == "Repair the engine", "motor dañado: reparar")
    caja.go()
    check(quieta(caja) and m.engine.llamadas == [("repair", "base")], "y se repara")

    # un modelo que ya no existe en ningún sitio
    raro = api.ModelRef("propio-1", "El mío", api.TABLE, (api.CLASSIFICATION,), "MIT", False)
    caja.look(raro)
    check("not in the catalogue" in caja.note.text() and not visible(caja.go_button),
          "un flujo con un modelo que no está ni se puede descargar: lo dice")
    # parar por cambio de modelo
    m = usa()
    m.pausa = 500
    caja.look(ref(m, "tabiclv2"))
    caja.go()
    hasta(lambda: caja.working)
    caja.look(ref(m, "chronos-3-mini"))
    check(quieta(caja) and hasta(lambda: "Chronos" in caja.note.text()) and not caja.paused,
          "al mirar otro modelo, la descarga anterior se para")
    caja.go()
    hasta(lambda: caja.working)
    caja.shutdown()
    check(hasta(lambda: caja.job.task is None), "cerrar a mitad de una descarga")
    n = len(m.bajadas)
    _qt.eventos(20)
    check(not [v for v in m.store.versions()] and len(m.bajadas) == n, "no deja nada a medias")


def condiciones():
    m = usa()
    ficha = m.ficha("tabfm-1.1")
    caja = ReadyBox()
    caja.look(entry=ficha)
    check("terms of use" in caja.note.text(), "avisa de que tiene condiciones")
    respuestas, vistas = [QDialog.DialogCode.Rejected, QDialog.DialogCode.Accepted], []
    antes = _shared.LicenceDialog.exec

    def exec_(self):
        vistas.append(self)
        return respuestas.pop(0)
    _shared.LicenceDialog.exec = exec_
    try:
        caja.go()
        check(not caja.working and not m.bajadas and not m.store.is_accepted(
            ficha.licence_record()), "si no se aceptan, ni se descarga ni se apunta")
        d = vistas[0]
        check(not d.accept_button.isDefault() and not d.accept_button.autoDefault(),
              "Intro no acepta por nadie")
        caja.go()
        check(quieta(caja) and hasta(lambda: caja.ready) and m.bajadas == ["tabfm-1.1"] and
              m.store.is_accepted(ficha.licence_record()), "al aceptar, se descarga")
        m.store.delete(ficha.version_id)
        caja.refresh()
        caja.go()
        check(quieta(caja) and len(vistas) == 2, "no se vuelven a pedir")
        # TabPFN: además, el inicio de sesión de sus autores
        respuestas.append(QDialog.DialogCode.Accepted)
        m.engine.estado["tabpfn"] = api.MISSING
        caja.look(entry=m.ficha("tabpfn-3"))
        check("browser" in caja.note.text() and caja.go_button.text() == "Install and sign in…",
              "TabPFN: dice que se abrirá el navegador")
        caja.go()
        check(quieta(caja) and hasta(lambda: caja.ready) and m.bajadas[-1] == "login tabpfn-3" and
              ("install", "tabpfn") in m.engine.llamadas, "e instala su parte e inicia la sesión")
        check("neither sees nor keeps" in _textos(vistas[-1]), "la contraseña no pasa por aquí")
    finally:
        _shared.LicenceDialog.exec = antes
    caja.shutdown()


def _textos(dialogo):
    from AnyQt.QtWidgets import QLabel
    return " ".join(w.text() for w in dialogo.findChildren(QLabel))


def motor():
    m = usa(motor=api.MISSING)
    caja = EngineBox(None)
    check(visible(caja.ready) and "engine is missing" in caja.ready.note.text(), "sin motor")
    caja.ready.go()
    check(hasta(lambda: caja.ready.ready) and "Installed" in caja.note.text(), "se instala solo él")
    m.engine.estado["base"] = api.DAMAGED
    caja.check()
    check(hasta(lambda: caja.job.task is None) and "Repaired: 1" in caja.note.text(),
          "comprobar y reparar: %s" % caja.note.text())
    caja.really_remove()
    check(hasta(lambda: caja.job.task is None and visible(caja.ready)) and m.client.cerrado and
          m.engine.estado["base"] == api.MISSING, "borrarlo cierra antes el proceso")
    caja.shutdown()


def elegir():
    m = usa("tabiclv2")
    caja, cambios = ModelBox([api.TABLE, api.IMAGE]), []
    caja.changed.connect(lambda: cambios.append(caja.ref.key))
    check(caja.ref.key == "tabiclv2" and caja.ready and caja.saved is None,
          "sin modelo conectado, el de por defecto")
    caja.set_kind(api.IMAGE)
    check(caja.ref.key == "dinov2-small" and not caja.ready and cambios == ["dinov2-small"],
          "con fotos, uno de imágenes")
    caja.set_kind(api.TABLE)
    i = [r.key for r in caja.options].index("tabfm-1.1")
    caja._picked(i)
    check(caja.ref.key == "tabfm-1.1" and "Research only" in caja.note.text(),
          "la etiqueta de la licencia queda a la vista")
    guardado = caja.saved
    check(set(guardado) >= {"version", "key", "name"} and m.store.root not in str(guardado),
          "se guarda la referencia, sin rutas")
    caja.connect_model(ref(m, "tabiclv2"))
    check(caja.ref.key == "tabiclv2" and not visible(caja.combo) and
          caja.saved["key"] == "tabfm-1.1", "el conectado manda, y no borra el elegido")
    caja.connect_model(None)
    check(caja.ref.key == "tabfm-1.1", "al desconectarlo vuelve el elegido")
    caja.shutdown()
    otra = ModelBox([api.TABLE], guardado)
    check(otra.ref.key == "tabfm-1.1", "al reabrir el flujo es el mismo")
    otra.shutdown()
    viejo = dict(guardado, version="tabfm-1.1-000000000000")
    otra = ModelBox([api.TABLE], viejo)
    check(otra.ref.version != viejo["version"] and otra.replaced is not None,
          "si el catálogo tiene otra revisión, usa esa y lo sabe")
    otra.shutdown()
    for basura in ("x", {"a": 1}, 7, dict(guardado, data="audio")):
        b = ModelBox([api.TABLE], basura)
        check(b.ref.key == "tabiclv2", "un ajuste estropeado no impide abrir")
        b.shutdown()


def idiomas():
    m = usa(motor=api.MISSING)
    caja = ModelBox([api.TABLE])
    i18n.set_language("es")
    caja.retranslate()
    check("Falta el motor" in caja.box.note.text(), "cambia de idioma")
    i18n.set_language("en")
    caja.shutdown()
    del m


if __name__ == "__main__":
    for parte in (preparar, condiciones, motor, elegir, idiomas):
        print("-", parte.__name__)
        parte()
    fin()
