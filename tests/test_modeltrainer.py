# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Model Trainer: entrenar, parar y seguir, y lo que enseña, con modelos de mentira.

``test_modeltrainer.py [parte…]`` lanza solo esas partes.
"""
import sys
import threading
import time
import warnings

import _qt
from _util import check, fin
from _modelos import fotos, ref, usa
from test_ajustar import tabla
from test_evaluar import ondas

from Orange.data import Domain

from orangecontrib.orange_gualbe_fund import api, fitting, i18n, images, runtime, scores
from orangecontrib.orange_gualbe_fund.core import evaluations
from orangecontrib.orange_gualbe_fund.core.design import Design
from orangecontrib.orange_gualbe_fund.widgets import _common, owmodeltrainer as mt, _shared
from orangecontrib.orange_gualbe_fund.widgets._i18n_qt import switch_language
from orangecontrib.orange_gualbe_fund.widgets.owfoundationevaluation import OWFoundationEvaluation
from orangecontrib.orange_gualbe_fund.widgets.owfoundationforecaster import OWFoundationForecaster
from orangecontrib.orange_gualbe_fund.widgets.owfoundationlearner import OWFoundationLearner
from orangecontrib.orange_gualbe_fund.widgets.owmodeltrainer import OWModelTrainer

warnings.simplefilter("ignore")
SIGLAS = {"AUC", "MCC", "F1", "RMSE", "R²", "CatBoost", "Language", "sMAPE"}   # iguales en los dos
POCO = {"own_numbers": True, "numbers": {
    p: {"steps": 40, "every": 5} for p in (
        "table/lora", "table/last", "table/scratch", "series/lora", "series/scratch", "image/lora",
        "image/scratch")}}


def pon(w, datos=None, **mas):
    w.set_data(datos)
    for k, v in mas.items():
        getattr(w, "set_" + k)(v)
    w.handleNewSignals()
    check(_qt.espera(w, 60), "prepara los datos")


def abre(datos=None, ajustes=None, **mas):
    w, sale = _qt.abre(OWModelTrainer, dict(POCO, **(ajustes or {})))
    pon(w, datos, **mas)
    return w, sale


def entrena(w):
    w.train()
    check(_qt.espera(w, 100), "acaba")


def hasta(cond, segundos=30):
    limite = time.monotonic() + segundos
    while not cond() and time.monotonic() < limite:
        _qt.eventos(1)
        time.sleep(.003)
    return cond()


def trabajos(m):
    return api.Trainings(m.store.root).all()


def vacio():
    m = usa()
    w, sale = abre(None)
    check(not w.go_button.isEnabled() and "not ready" in w.note.text() and sale["model"] is None
          and not w.model_box.isHidden(), "sin el modelo, dice dónde conseguirlo")
    w.train()
    w.pause()
    w.finish()
    w.send_report()
    pon(w, tabla())
    check(not w.go_button.isEnabled() and w.made is None, "con datos y sin modelo tampoco se puede")
    _qt.cierra(w)
    usa(motor=api.MISSING)
    w, _ = abre(None, {"mode": api.SCRATCH})
    check(not w.go_button.isEnabled() and not w.need_box.isHidden() and "engine" in
          w.need_box.note.text().lower(), "sin motor, un modelo propio pide instalarlo")
    _qt.cierra(w)
    m = usa("tabiclv2")
    w, sale = abre(None)
    check(w.trouble is not None and not w.go_button.isEnabled(), "un ajuste, sin datos, no se puede")
    pon(w, tabla().transform(Domain(tabla().domain.attributes)))
    check(w.trouble is not None and not w.go_button.isEnabled(),
          "sin objetivo lo dice: %s" % w.trouble)
    pon(w, tabla(8))
    check("To train a model" in str(w.trouble) and "there are 8" in str(w.trouble),
          "con muy pocas habla de entrenar, no de evaluar: %s" % w.trouble)
    infinita = tabla()
    with infinita.unlocked():
        infinita.X[3, 1] = float("inf")
    pon(w, infinita)
    check("infinite" in str(w.trouble) and "x1" in str(w.trouble) and not w.go_button.isEnabled()
          and not trabajos(m), "un valor infinito se dice antes de empezar: %s" % w.trouble)
    pon(w, tabla(12))
    check("too few" in str(w.trouble) and not _qt.mensajes(w), "pocas filas: %s" % w.trouble)
    pon(w, tabla())
    check(w.trouble is None and w.go_button.isEnabled(), "y con datos buenos se puede")
    _qt.cierra(w)


def ligera():
    """La medida final no pasa por el hilo de la ventana, y cada comparación se hace una vez."""
    usa("tabiclv2")
    hechas, remuestrea, una = [], fitting.resampled, scores.single

    def apunta(ev, main, a, b, *resto, **mas):
        hechas.append((threading.current_thread(), a, b))
        return remuestrea(ev, main, a, b, *resto, **mas)

    def mide(main, *resto):
        f, quien = una(main, *resto), threading.current_thread()
        check(quien is not threading.main_thread(), "las medidas, fuera de la ventana")
        return f
    fitting.resampled, scores.single = apunta, mide
    try:
        w, _ = abre(tabla())
        entrena(w)
        for _ in range(3):
            w.show_all()
        w.result_text()
        w.send_report()
        for idioma in ("es", "en"):
            switch_language(idioma)
    finally:
        fitting.resampled, scores.single = remuestrea, una
    check(w.result is not None and len(hechas) == 2 == len({h[1:] for h in hechas})
          and all(h[0] is not threading.main_thread() for h in hechas),
          "cada comparación se calcula una vez, y no en la ventana: %s" % hechas)
    _qt.cierra(w)


def completo():
    m = usa("tabiclv2")
    d = tabla()
    w, sale = abre(d)
    check(w.go_button.text() == "Train" and "It learns from" in w.note.text()
          and sale["model"] is None and len(sale["held_out"]) == w.made.counts()[2],
          "lo apartado sale antes de entrenar")
    entrena(w)
    r = sale["model"]
    check(r is not None and w.old["parent"] is None and w.old["base"] == ref(m, "tabiclv2").version
          and w.old["state"] == api.DRAFT and w.old["kind"] == api.OWN, "sale una versión propia")
    check(len(sale["history"]) > 3 and sale["history"].domain["Validation error"] is not None,
          "y su curva")
    check(w.tabs.currentIndex() == mt.RESULT and "TabICLv2" in w.result_text()
          and "has not seen" in w.result_text(), "enseña el resultado junto al original")
    antes = w.size()
    w.resize(700, 480)
    _qt.eventos(20)
    ancho = w.tabs.widget(mt.RESULT).viewport().width()
    check(max(n.width() for n in (w.verdict, w.remarks, w.result_area)) <= ancho
          and w.result_note.width() >= w.result_note.minimumWidth() and w.verdict.text()
          and w.result_note.height() >= w.result_note.heightForWidth(w.result_note.width())
          and w.result_area.viewport().height() >= w.result_note.height()
          and "has not seen" in w.remarks.text(), "en estrecho, solo la tabla se desplaza de lado")
    w.resize(antes)
    informes = evaluations.read(m.store.get(r.version))
    check(len(informes) == 1 and informes[0].fair and informes[0].reference_metrics,
          "la medida queda guardada, con su referencia")
    check(w.go_button.isEnabled() is False and not trabajos(m), "no se repite, ni queda nada a medias")

    # con las filas de entrenar no se puede sacar pecho; con las apartadas, sí
    e, _ = _qt.abre(OWFoundationEvaluation, {"folds": 3, "repeats": 1})
    e.insert_model(0, r)
    for datos, justo in ((d, False), (sale["held_out"], True)):
        e.set_data(datos)
        e.handleNewSignals()
        e.evaluate()
        _qt.espera(e, 60)
        check(e.save_button.isEnabled() is justo and ("Nothing can be concluded" in
              e.result_note.text()) is not justo, "evaluarlo con %d filas" % len(datos))
    _qt.cierra(e)

    n = len(m.store.versions())
    otro, sale2 = abre(d)
    check(otro.old is not None and sale2["model"].version == r.version
          and not otro.go_button.isEnabled() and "Trained" in otro.note.text(),
          "al reabrir el flujo lo encuentra hecho")
    otro._set("seed", 3)
    _qt.espera(otro)
    check(otro.old is None and sale2["model"] is None and otro.go_button.isEnabled(),
          "con otra semilla es otro")
    entrena(otro)
    check(len(m.store.versions()) == n + 1, "y sale otra versión")
    m.store.delete(sale2["model"].version, weights=True)
    _shared.bus.changed.emit()
    _qt.espera(otro)
    check(otro.old is None and sale2["model"] is None and otro.go_button.isEnabled(),
          "si se borra, deja de salir")
    w.send_report()
    _qt.cierra(w, otro)


def pausa():
    m = usa("tabiclv2")
    d = tabla()
    entero, sale0 = abre(d, {"seed": 7})
    entrena(entero)
    curva = [(r["step"], r["value"]) for r in entero.history]
    m.store.delete(sale0["model"].version, weights=True)
    _qt.cierra(entero)

    m.client.paso = .02
    w, sale = abre(d, {"seed": 7})
    w.train()
    check(hasta(lambda: w.live and w.live["step"] >= 10) and w.pause_button.isVisibleTo(w)
          and not w.data_box.isEnabled() and "Step" in w.time_note.text(), "en marcha, enseña por dónde va")
    w.pause()
    check("Saving" in w.time_note.text() and not w.pause_button.isEnabled(), "avisa de que guarda")
    _qt.espera(w)
    check(w.paused_job is not None and w.paused_job.step >= 10 and w.go_button.text()
          == "Continue training" and "Paused at step" in w.note.text() and sale["model"] is None
          and "(1)" in w.tabs.tabText(mt.PENDING) and not _qt.mensajes(w), "queda en pausa")
    va = w.paused_job.step
    _qt.cierra(w)

    # cambiar un ajuste no lo pierde, y se puede volver
    w, sale = abre(d, {"seed": 7})
    check(w.paused_job is not None and w.paused_job.step == va and w.history,
          "al reabrir sigue ahí, con su curva")
    w._set("apart", 30)
    _qt.espera(w)
    check(w.paused_job is None and len(trabajos(m)) == 1 and w.go_button.text() == "Train",
          "con otros ajustes es otro, y el parado se conserva")
    w._set("seed", 0)
    w.tabs.setCurrentIndex(mt.PENDING)
    w.table.select_keys([trabajos(m)[0].key])
    w.use_settings()
    _qt.espera(w)
    check(w.paused_job is not None and w.seed == 7 and w.apart == 20 and w.kept is not None
          and not _qt.mensajes(w), "«volver a sus ajustes» lo recupera")
    m.client.paso = 0
    entrena(w)
    check([(r["step"], r["value"]) for r in w.history] == curva and sale["model"] is not None
          and not trabajos(m), "sigue y da lo mismo que sin parar")
    w._drop_design()
    _qt.espera(w)
    check(w.kept is None and w.old is not None, "sin el diseño retomado, es el mismo entrenamiento")

    # con otros datos no se encuentra, y se dice
    m.client.paso = .02
    w._set("seed", 8)
    _qt.espera(w)
    w.train()
    hasta(lambda: w.live and w.live["step"] >= 5)
    w.pause()
    _qt.espera(w)
    pon(w, tabla(semilla=5))
    w._show_pending()
    w.table.select_keys([trabajos(m)[0].key])
    w.use_settings()
    _qt.espera(w)
    check(w.paused_job is None and any("not that of the training" in t for t in _qt.mensajes(w))
          and len(trabajos(m)) == 1, "con otros datos lo dice, y no lo borra")
    w.set_model(ref(m, "tabiclv2"))
    w.handleNewSignals()
    _qt.espera(w)
    w.table.select_keys([trabajos(m)[0].key])
    w.use_settings()
    check(any("Disconnect" in t for t in _qt.mensajes(w)), "con un modelo conectado no se cambia")
    w.really_remove(trabajos(m)[0])
    check(not trabajos(m) and w.table.isHidden(), "y se puede borrar")
    _qt.cierra(w)


def terminar():
    m = usa("tabiclv2")
    m.client.paso = .02
    w, sale = abre(tabla())
    w.train()
    hasta(lambda: w.live and w.live["step"] >= 10)
    w.finish()
    check(_qt.espera(w) and sale["model"] is not None and w.old["training"]["step"] < 40
          and "You have finished it" in w.note.text() and not trabajos(m), "«terminar ya»")
    w._set("seed", 1)
    _qt.espera(w)
    w.train()
    hasta(lambda: w.live and w.live["step"] >= 10)
    w.pause()
    _qt.espera(w)
    check(w.finish_button.isVisibleTo(w) and w.finish_button.isEnabled(), "también estando en pausa")
    w.finish()
    check(_qt.espera(w) and sale["model"] is not None, "termina con lo que tenía")

    # se cierra el widget o se cambian los datos a mitad: no se pierde
    w._set("seed", 2)
    _qt.espera(w)
    w.train()
    hasta(lambda: w.live and w.live["step"] >= 10)
    _qt.cierra(w)
    check(len(trabajos(m)) == 1 and trabajos(m)[0].step >= 10 and not trabajos(m)[0].running,
          "al cerrar, guarda")
    w, _ = abre(tabla(), {"seed": 2})
    check(w.paused_job is not None, "y al abrir lo ofrece")
    w.train()
    hasta(lambda: w.live and w.live["step"] >= 20)
    w.set_data(tabla(semilla=9))
    w.handleNewSignals()
    _qt.espera(w)
    check(w.paused_job is None and hasta(lambda: not trabajos(m)[0].running)
          and trabajos(m)[0].step >= 20, "al cambiar los datos, también")
    _qt.cierra(w)

    # el proceso se muere
    antes = {j.key for j in trabajos(m)}
    m.client.paso, m.client.falla_al = 0, 25
    w, sale = abre(tabla(), {"seed": 4})
    entrena(w)
    check(_qt.mensajes(w) and sale["model"] is None and w.go_button.isEnabled(),
          "si se cae el motor, lo dice: %s" % _qt.mensajes(w))
    check({j.key for j in trabajos(m)} == antes and w.paused_job is None,
          "y lo que falla sin nada guardado no queda en «Sin acabar»")
    m.client.falla_al = None
    entrena(w)
    check(sale["model"] is not None and not _qt.mensajes(w), "y al volver a pulsar acaba")
    _qt.cierra(w)


def dos():
    m = usa("tabiclv2")
    m.client.paso = .02
    a, sale_a = abre(tabla())
    b, sale_b = abre(tabla())
    a.train()
    hasta(lambda: a.live and a.live["step"] >= 5)
    pon(b, tabla())
    check(b.elsewhere and not b.go_button.isEnabled() and "another window" in b.time_note.text(),
          "el mismo, en dos ventanas: la segunda espera")
    _qt.espera(a)
    check(hasta(lambda: b.old is not None, 10) and sale_b["model"].version
          == sale_a["model"].version, "y recoge el resultado")
    ventanas = [abre(tabla(), {"seed": s})[0] for s in (11, 12, 13)]
    for w in ventanas[:2]:
        w.train()
    hasta(lambda: all(w.live and w.live["step"] >= 2 for w in ventanas[:2]))
    pon(ventanas[2], tabla())
    check("already running" in str(ventanas[2].trouble) and not ventanas[2].go_button.isEnabled(),
          "tres a la vez no: %s" % ventanas[2].trouble)
    for w in ventanas[:2]:
        w.pause()
        _qt.espera(w)
    check(hasta(lambda: ventanas[2].trouble is None and ventanas[2].go_button.isEnabled(), 10),
          "al quedar sitio, se puede")
    _qt.cierra(a, b, *ventanas)


def tipos():
    m = usa("tabiclv2", "chronos-2-small", "dinov2-small")
    s = ondas(160, 2, True)
    w, sale = abre(s, {"horizon": 6})
    w.targets = ["serie 0 ñ", "serie 1 ñ"]
    w.refresh()
    _qt.espera(w)
    check(w.kind == api.SERIES and w.model_box.ref.key == "chronos-2-small"
          and "Chronos-3" in w.without_note.text() and "next" in w.note.text(),
          "series: propone uno que se puede ajustar, y dice cuál no")
    entrena(w)
    check(sale["model"].data == api.SERIES and sale["held_out"] is s and w.result is not None,
          "series, de principio a fin: %s" % _qt.mensajes(w))
    pon(w, s, validation=s)
    check("not used with series" in w.note.text(), "con series la validación es el final")
    w.validation = None
    _qt.cierra(w)

    fotos_ = images.read_folder(fotos(n=30))
    w, sale = abre(fotos_, {"apart": 30})
    check(w.kind == api.IMAGE and "images" in w.note.text() and w.trouble is None,
          "imágenes: %s %s" % (w.note.text(), w.trouble))
    entrena(w)
    check(sale["model"] is not None and sale["model"].data == api.IMAGE, "imágenes, de principio a "
          "fin: %s" % _qt.mensajes(w))
    w._set("mode", api.SCRATCH)
    _qt.espera(w)
    check(w.design().kind in ("convolution", "transformer") and w.design().mode == api.SCRATCH
          and "will not match" in w.note.text(), "uno propio de imágenes")
    entrena(w)
    check(sale["model"] is not None, "y se entrena: %s" % _qt.mensajes(w))
    _qt.cierra(w)

    w, sale = abre(None, {"mode": api.SCRATCH})
    check(w.go_button.isEnabled() and w.trouble is None and sale["held_out"] is None
          and not w.apart_spin.isVisibleTo(w), "desde cero, sin datos")
    entrena(w)
    check(sale["model"] is not None and w.result is None and not w.go_button.isEnabled()
          and "without any measure" in w.result_text(), "sale sin medir, y se dice")
    pon(w, tabla(), design=Design.tune(ref(m, "tabiclv2"), api.LAST, name="El mío"))
    check(w.design().name == "El mío" and not w.design_note.isHidden() and w.model_box.isHidden()
          and w.own_row.isHidden(), "un diseño conectado manda")
    entrena(w)
    check(sale["model"].name.startswith("El mío"), "y se entrena")
    _qt.cierra(w)


def avisos():
    m = usa("tabiclv2", "chronos-3-small")
    w, sale = abre(tabla(), model=ref(m, "chronos-3-small"))
    check(w.trouble is not None and not w.go_button.isEnabled(), "Chronos-3 no: %s" % w.trouble)
    pon(w, tabla(), model=ref(m, "tabpfn-3"))
    check(w.trouble is not None and not w.go_button.isEnabled(), "TabPFN no: %s" % w.trouble)
    pon(w, tabla(), model=None)
    check(w.trouble is None and w.go_button.isEnabled(), "y al desconectarlo se puede")
    # un ritmo ridículo no mejora nada
    w._own_set(True)
    w._rate_typed("nada")
    w._rate_typed("9")
    check(w.numbers["table/lora"].get("rate") is None, "un ritmo imposible no se acepta")
    w._rate_typed("1e-7")
    _qt.espera(w)
    entrena(w)
    if w.old is None:
        check("has not improved" in w.note.text() and sale["model"] is None
              and not m.store.versions(kind=api.OWN), "si no mejora se dice y no sale versión")
    else:
        check(w.old["training"]["best"] > 0, "mejora poco")
    _qt.cierra(w)

    nada = usa("tabiclv2")
    nada.client.falla = api.ModelError("The model needs at least two rows with a known target.")
    w, sale = abre(tabla())
    entrena(w)
    check(sale["model"] is not None and (_qt.mensajes(w) or "could not be measured"
          in w.result_text()), "si falla la medida, la versión no se pierde")
    nada.client.falla = None
    if w.go_button.isEnabled():
        entrena(w)
        check(evaluations.measured(w.old) and w.go_button.text() != "Train", "y se puede medir después")
    _qt.cierra(w)


def vecinos():
    """Lo que dicen Foundation Learner y Forecaster de unas filas que el modelo ya vio."""
    m = usa("tabiclv2", "chronos-2-small")
    d = tabla()
    w, sale = abre(d)
    entrena(w)
    learner, da = _qt.abre(OWFoundationLearner)
    for datos, justo in ((d, False), (sale["held_out"], True)):
        learner.set_data(datos)
        learner.set_model(sale["model"])
        learner.handleNewSignals()
        _qt.espera(learner)
        t = learner.note.text()
        check(("learnt from" in t and "Nothing can be concluded" in t) is not justo
              and da["predictions"] is not None and da["model"] is not None,
              "Foundation Learner con %d filas" % len(datos))
    _qt.cierra(w, learner)

    s = ondas(160, 2, True)
    w, sale = abre(s, {"horizon": 6})
    w.targets = ["serie 0 ñ", "serie 1 ñ"]
    w.refresh()
    _qt.espera(w)
    entrena(w)
    f, _ = _qt.abre(OWFoundationForecaster, {"horizon": 6, "test": True})
    for datos, justo in ((s[:100], False), (s, True)):
        f.set_data(datos)
        f.set_model(sale["model"])
        f.handleNewSignals()
        _qt.espera(f)
        t = " ".join(x.text() for x in f.findChildren(_common.Note)) + " ".join(_qt.mensajes(f))
        check(("learnt from" in t) is not justo, "Foundation Forecaster con %d pasos: %s" % (
            len(datos), "" if justo else t[-300:]))
    _qt.cierra(w, f)


def idiomas():
    m = usa("tabiclv2")
    m.client.paso = .02
    w, _ = abre(tabla())
    for lengua in ("es", "en", "es"):
        switch_language(lengua)
        for i in range(3):
            w.tabs.setCurrentIndex(i)
        _qt.eventos()
    check(w.go_button.text() == "Entrenar" and "Aprende de" in w.note.text(), "en español")
    w.train()
    hasta(lambda: w.live and w.live["step"] >= 5)
    w.pause()
    _qt.espera(w)
    w._show_pending()
    check(w.table.rows_model.rowCount() == 1 and "En pausa" in w.note.text(), "la lista, en español")
    for c in range(w.table.rows_model.columnCount()):
        i = w.table.rows_model.index(0, c)
        w.table.rows_model.data(i), w.table.rows_model.data(i, 3)
    w.send_report()
    entrena(w)
    w.send_report()
    for modo in api.MODES:
        w._set("mode", modo)
        _qt.espera(w)
        for a in w._archs():
            w._set("arch", a)
            _qt.espera(w)
    faltan = set(i18n.missing_keys()) - SIGLAS
    check(not faltan, "no falta ningún texto %s" % sorted(faltan))
    switch_language("en")
    _qt.cierra(w)
    malo = {"mode": 3, "arch": "x", "size_name": None, "apart": 900, "seed": -5, "horizon": "a",
            "device": "tpu", "own_numbers": "sí", "numbers": {"table/lora": {"steps": 1e9, "x": 1}},
            "model_name": 4, "group": None, "by": 3, "targets": "a", "saved_design": {"kind": "x"},
            "saved_model": {"a": 1}}
    w, _ = _qt.abre(OWModelTrainer, malo)
    pon(w, tabla())
    check(w.mode == api.LORA and w.apart == 50 and w.numbers == {"table/lora": {}}
          and w.kept is None and w.trouble is None, "ajustes guardados estropeados")
    _qt.cierra(w)


if __name__ == "__main__":
    for prueba in (vacio, ligera, completo, pausa, terminar, dos, tipos, avisos, vecinos, idiomas):
        if len(sys.argv) == 1 or prueba.__name__ in sys.argv[1:]:
            print("-", prueba.__name__)
            prueba()
    runtime.use(None)
    fin()
