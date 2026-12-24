# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Foundation Evaluation: datos de cada tipo, varios modelos, parar y seguir, guardar y repetir."""
import itertools
import json
import os
import sys
import time
import warnings

import numpy as np

import _qt
from _util import carpeta, check, fin
from _modelos import base_libre, familia, fotos, propia, ref, usa
from test_evaluar import C, ondas, tabla

from AnyQt.QtGui import QTextDocument, QTextOption

from Orange.data import DiscreteVariable, Domain, StringVariable, Table
from Orange.widgets.evaluate.owcalibrationplot import OWCalibrationPlot
from Orange.widgets.evaluate.owconfusionmatrix import OWConfusionMatrix
from Orange.widgets.evaluate.owrocanalysis import OWROCAnalysis

from orangecontrib.orange_gualbe_fund import api, evaluate, i18n, images, references, runtime, scores
from orangecontrib.orange_gualbe_fund.core import evaluations
from orangecontrib.orange_gualbe_fund.widgets import _shared, owfoundationevaluation as fe
from orangecontrib.orange_gualbe_fund.widgets._i18n_qt import switch_language
from orangecontrib.orange_gualbe_fund.widgets.owfoundationevaluation import OWFoundationEvaluation

warnings.simplefilter("ignore")
CORTO = {"folds": 3, "repeats": 1}


def abre(datos, refs=(), ajustes=None, **kw):
    w, sale = _qt.abre(OWFoundationEvaluation, dict(CORTO, **(ajustes or {}), **kw))
    for i, r in enumerate(refs):
        w.insert_model(i, r)
    w.set_data(datos)
    w.handleNewSignals()
    return w, sale


def corre(w):
    w.evaluate()
    check(_qt.espera(w, 100), "acaba")


def texto(w):
    return w.result_note.text()


def visibles(w):
    return {l.text() for l, x, _ in w.lines if not x.isHidden() and not l.isHidden()}


def tres_vistas(w):
    """Pasa por las tres pestañas y todos los gráficos."""
    for i in range(3):
        w.tabs.setCurrentIndex(i)
    for i in range(w.chart_combo.count()):
        w._other_chart(i)
    _qt.eventos()


def vacio():
    m = usa()
    w, sale = abre(None)
    check("Connect the data" in texto(w) and not w.go_button.isEnabled() and not w.stale,
          "sin datos dice qué conectar")
    tres_vistas(w)
    w.send_report()
    w.set_data(tabla(60))
    w.handleNewSignals()
    check(not w.go_button.isEnabled() and not w.model_box.isHidden() and not w.model_box.box.isHidden(),
          "sin el modelo ofrece conseguirlo, y no se puede evaluar")
    w.evaluate()
    w.set_data(tabla(60, 0))
    w.handleNewSignals()
    r = ref(m, "tabiclv2")
    w.insert_model(0, r)
    w.handleNewSignals()
    check(w.model_box.isHidden() and "is not on this computer" in w.models_note.text(),
          "conectado uno que no está: se dice")
    corre(w)
    check("has failed" in texto(w) and "No model could be evaluated" in texto(w)
          and sale["scores"] is not None and sale["scores"][0].metas[2] != "",
          "y si se evalúa, falla aparte, con su causa, y las referencias siguen")
    w.set_data(None)
    w.handleNewSignals()
    check(sale["scores"] is None or w.outcome is None, "al quitar los datos se vacía")
    _qt.cierra(w)


def tablas():
    m = usa("tabiclv2")
    a, b, c = familia(m)
    r, mio = ref(m, "tabiclv2"), api.ModelRef.of_manifest(m.store.get(c), m.catalog)
    for clases, n in itertools.product((2, 3, 0), (1, 2)):
        w, sale = abre(tabla(60, clases), [r, mio][:n])
        nombre = "%d clases y %d modelos: " % (clases, n)
        check({"Parts:", "Repetitions:", "Keep together:", "Seed:", "Run on:"} == visibles(w)
              and "It will take about" in w.time_note.text() and "scores" not in sale
              and w.task is None, nombre + "no empieza solo, y dice cuánto tarda")
        corre(w)
        t, o = sale["scores"], w.outcome
        check(o.done == 3 and len(t) == n + 3 and not w.go_button.isEnabled()
              and not _qt.mensajes(w), nombre + "termina")
        check(all(np.isclose(t[i].x[j], o.rows[i].metrics.get(k, np.nan), 1e-12, equal_nan=True) for i in range(n) for j, k in enumerate(
            k for k in scores.OF_TASK[o.task] if any(k in x.metrics for x in o.rows))),
              nombre + "la tabla dice lo mismo que la ventana")
        res = sale["results"]
        check(res is not None and len(res.learner_names) == n + 3 and len(res.actual) == 60,
              nombre + "resultados para los widgets de Orange")
        html = texto(w)
        check("Cost" in html and "What they were trained on" in html and "it may be in there" in html
              and "Nadeau" in html and ("Holm" in html) == (n > 1), nombre + "coste, contaminación y prueba")
        check(any(x in html for x in ("improves on", "does not improve", "does worse", "does better here")),
              nombre + "conclusión")
        if not clases:
            check("Without intervals" in html, nombre + "dice quién no da intervalos")
        tres_vistas(w)
        for i in range(w.main_combo.count()):
            w._other_main(i)
            check(w.outcome.main == w.main_combo.currentData() and w.task is None,
                  nombre + "comparar por %s sin recalcular" % w.main)
        w.send_report()
        _qt.cierra(w)


def orange():
    """Los widgets de evaluación de Orange aceptan lo que sale."""
    m = usa("tabiclv2")
    for clases in (2, 3):
        w, sale = abre(tabla(90, clases), [ref(m, "tabiclv2")], repeats=2)
        corre(w)
        for cls in (OWConfusionMatrix, OWROCAnalysis, OWCalibrationPlot):
            o = cls()
            (o.set_results if hasattr(o, "set_results") else o.set_rocdata)(sale["results"])
            o.handleNewSignals() if hasattr(o, "handleNewSignals") else None
            _qt.eventos()
            check(not [str(x) for x in o.Error.active], "%s con %d clases" % (cls.name, clases))
            if cls is OWConfusionMatrix:
                check(o.learners[0] == "TabICLv2", "con su nombre")
            o.onDeleteWidget()
            o.deleteLater()
        _qt.cierra(w)


def con_series():
    m = usa("chronos-3-mini", "chronos-3-tiny")
    a, b = ref(m, "chronos-3-mini"), ref(m, "chronos-3-tiny")
    for k, tiempo in itertools.product((1, 9), (False, True)):
        d = ondas(k=k, tiempo=tiempo)
        nombres = [v.name for v in d.domain.attributes if not v.is_time]
        w, sale = abre(d, [a, b], horizon=6, targets=nombres)
        nombre = "%d series, tiempo %s: " % (k, tiempo)
        check({"Columns:", "Steps ahead:", "Origins:", "Run on:"} == visibles(w)
              and w.sample_check.isHidden(), nombre + "sus opciones")
        corre(w)
        html = texto(w)
        check(w.outcome.done == 3 and w.outcome.size == k and sale["results"] is None
              and len(sale["scores"]) == (4 if tiempo else 5), nombre + "termina")
        check(("too few series" in html) == (k == 1) and ("p " in html), nombre + "sin valor p si no basta")
        check([w.chart_combo.itemData(i) for i in range(3)] == ["reliability", "steps", "cuts"],
              nombre + "error por paso")
        tres_vistas(w)
        w.send_report()
        _qt.cierra(w)
    # una tabla larga: una serie por cada valor de una columna
    d = ondas(k=1)
    tienda = DiscreteVariable("tienda", ("A", "B"))
    larga = Table.from_numpy(Domain([d.domain[0]], None, [tienda]), np.r_[d.X, d.X + 3], None,
                             np.repeat([[0.], [1.]], 80, axis=0))
    w, sale = abre(larga, [a], horizon=6, by="tienda")
    check("One for each:" in visibles(w) and w.by_combo.currentText() == "tienda", "una por tienda")
    corre(w)
    check(w.outcome.size == 2, "dos series")
    w.by_combo.setCurrentIndex(0)
    w.by_combo.activated.emit(0)
    check(w.stale and not w.stale_note.isHidden() and w.go_button.isEnabled(), "otro ajuste: se avisa")
    # sin ninguna columna elegida
    w.targets = []
    w.show_all()
    corre(w)
    check(w.outcome is None and w.Error.failure.is_shown(), "sin columnas: lo dice, y no se rompe")
    # demasiado cortas
    w.set_data(ondas(n=8, k=1))
    w.targets = None
    w.handleNewSignals()
    corre(w)
    check("too short" in str(w.Error.failure), "demasiado cortas: se dice")
    _qt.cierra(w)


def con_imagenes():
    m = usa("dinov2-small")
    d = images.read_folder(fotos(n=12))
    w, sale = abre(d, [ref(m, "dinov2-small")])
    check(w.kind == api.IMAGE and "Images:" not in visibles(w), "una sola columna: no se pregunta")
    corre(w)
    check(w.outcome.done == 3 and len(sale["scores"]) == 4 and sale["results"] is not None,
          "imágenes: termina")
    tres_vistas(w)
    w2, _ = abre(d)
    check(w2.kind == api.IMAGE, "sin modelo conectado, propone uno de imágenes")
    _qt.cierra(w, w2)


def parar():
    m = usa("tabiclv2")
    r = ref(m, "tabiclv2")
    d = tabla(60)
    w, sale = abre(d, [r], folds=5)
    m.client.tarda = .15
    w.evaluate()
    check(not w.stop_button.isHidden() and w.go_button.isHidden(), "se puede parar")
    fin_ = time.monotonic() + 60
    while time.monotonic() < fin_ and (w.outcome is None or w.outcome.done < 2):
        _qt.eventos(1)
        time.sleep(.005)
    check("So far, with" in texto(w) and "left" in w.time_note.text(), "va enseñando lo que hay")
    w.stop()
    hechas = w.outcome.done
    check(2 <= hechas < 5 and w.go_button.text() == "Continue" and w.task is None
          and len(sale["scores"]) == 4 and sale["results"] is not None, "parar conserva lo hecho")
    check(not w.save_button.isEnabled() and "finished" in w.why_note.text(), "a medias no se guarda")
    tres_vistas(w)
    w.send_report()
    pedidas = sum(op == "predict" for op, *_ in m.client.pedidos)
    m.client.tarda = 0
    corre(w)
    check(w.outcome.done == 5 and sum(op == "predict" for op, *_ in m.client.pedidos) - pedidas
          <= 5 - hechas + 1, "y seguir no lo repite")
    entera = w.outcome.rows[0].metrics
    w2, _ = abre(d, [r], folds=5)
    corre(w2)
    check(w2.outcome.rows[0].metrics == entera, "sale lo mismo que de una vez")
    # cambiar de datos en marcha
    m.client.tarda = .1
    w.set_data(tabla(60, 3, semilla=4))
    w.handleNewSignals()
    check(w.outcome is None, "con otros datos se olvida lo anterior")
    w.evaluate()
    _qt.eventos()
    w.set_data(tabla(60, 0))
    w.handleNewSignals()
    check(w.task is None and w.run is None, "cambiar de datos para el cálculo")
    m.client.tarda = 0
    corre(w)
    check(w.outcome.task == api.REGRESSION and w.outcome.done == 5, "y se puede volver a empezar")
    w.evaluate()
    m.client.tarda = .3
    w.folds = 4
    w.evaluate()
    _qt.cierra(w, w2)                    # con una tarea en marcha
    m.client.tarda = 0


def salidas():
    """Cuando la ventana se vacía, por lo que sea, las salidas también."""
    m = usa("tabiclv2", "chronos-3-mini")
    r, serie = ref(m, "tabiclv2"), ref(m, "chronos-3-mini")
    solo_clases = base_libre(m, tasks=["classification"])
    solo_clases = api.ModelRef.of_manifest(m.store.get(solo_clases["id"]), m.catalog)

    def otros(d):
        def cambia(w):
            w.set_data(d)
            w.handleNewSignals()
        return cambia

    def modelo(que):
        def cambia(w):
            w.set_model(0, que)
            w.handleNewSignals()
        return cambia

    def con_otros_ajustes(w):
        w._set("folds", 4)
        check(sale["scores"] is not None and w.outcome is not None, "con otros ajustes aún se ve lo anterior")
        w.evaluate()

    caminos = {"otros datos": otros(tabla(60, 3, semilla=4)), "sin datos": otros(None),
               "datos de otro tipo": otros(ondas(3, 60)), "otro objetivo": otros(tabla(60, 0)),
               "los mismos, copiados": otros(tabla(60)), "un modelo de otro tipo": modelo(serie),
               "otros ajustes": con_otros_ajustes}
    for nombre, cambia in caminos.items():
        w, sale = abre(tabla(60), [r])
        corre(w)
        check(sale["scores"] is not None and sale["results"] is not None, "hay algo enviado")
        cambia(w)
        check(w.outcome is None and sale["scores"] is None and sale["results"] is None,
              nombre + ": se vacían a la vez")
        w.halt()
        _qt.cierra(w)
    # un modelo que no vale para el objetivo: lo medido se guarda, pero ni se enseña ni se envía
    w, sale = abre(tabla(60, 0), [r])
    corre(w)
    modelo(solo_clases)(w)
    check(w.trouble is not None and w.outcome is None and sale["scores"] is None
          and sale["results"] is None, "un modelo que no sabe hacerlo: también")
    tres_vistas(w)
    modelo(r)(w)
    check(w.trouble is None and w.go_button.text() == "Continue" and "3 calculations" in w.time_note.text()
          and w.outcome.done == 0 and sale["scores"] is None, "y al volver, solo falta el modelo")
    corre(w)
    check(w.outcome.done == 3 and len(sale["scores"]) == 4, "y se envía al acabar")
    # al seguir calculando tras el cambio, lo enviado es de los datos nuevos
    otros(tabla(60, 3, semilla=4))(w)
    corre(w)
    check(len(sale["results"].domain.class_var.values) == 3 and len(sale["results"].actual) == 60
          and w.outcome.size == 60, "y lo siguiente que sale es de los datos nuevos")
    # quitar y poner los mismos datos no deja nada a medias
    m.client.tarda = .1
    w._set("folds", 5)
    w.evaluate()
    fin_ = time.monotonic() + 60
    while time.monotonic() < fin_ and (w.outcome is None or w.outcome.done < 1):
        _qt.eventos(1)
        time.sleep(.005)
    otros(None)(w)
    check(w.task is None and sale["scores"] is None and w.outcome is None, "en mitad de un cálculo: también")
    m.client.tarda = 0
    _qt.cierra(w)


def varios():
    """Poner, cambiar y quitar modelos: lo ya medido no se repite."""
    m = usa("tabiclv2", "chronos-3-mini")
    a, b, c = familia(m)
    r, mio = ref(m, "tabiclv2"), api.ModelRef.of_manifest(m.store.get(a), m.catalog)
    w, sale = abre(tabla(60), [r])
    corre(w)
    antes = w.outcome.row(r.version).metrics
    n = len(m.client.pedidos)
    w.insert_model(1, mio)
    w.handleNewSignals()
    check(w.go_button.text() == "Continue" and "3 calculations" in w.time_note.text(), "solo falta el nuevo")
    corre(w)
    pedidas = [p for p in m.client.pedidos[n:] if p[0] == "predict"]
    check(len(pedidas) == 3 and w.outcome.row(r.version).metrics == antes and len(w.outcome.comparisons) == 3,
          "y no se repite lo del otro")
    w.remove_model(0)
    w.handleNewSignals()
    check([x.who.key for x in w.outcome.rows][0] == mio.version and len(w.outcome.comparisons) == 1
          and not w.go_button.isEnabled() and len(sale["scores"]) == 4, "quitar uno quita lo suyo")
    w.insert_model(1, mio)
    w.handleNewSignals()
    check(len(w.refs) == 1, "el mismo dos veces cuenta una")
    w.set_model(1, None)
    w.handleNewSignals()
    check(len(w.refs) == 1, "uno que aún no llega no estorba")
    # uno de otro tipo de datos, junto a uno que sí vale
    w.insert_model(2, ref(m, "chronos-3-mini"))
    w.handleNewSignals()
    corre(w)
    check("is not for this kind of data" in texto(w) and w.outcome.row(mio.version).metrics,
          "uno que no es para estos datos sale aparte y no tumba al otro")
    # y él solo
    w2, _ = abre(tabla(60), [ref(m, "dinov2-small")])
    check(w2.trouble is not None and not w2.go_button.isEnabled()
          and "color:#C23B3B" in texto(w2), "él solo: se dice, y no se puede empezar")
    w2.evaluate()
    check(w2.task is None, "ni a la fuerza")
    _qt.cierra(w, w2)


def fallos():
    m = usa("tabiclv2")
    r = ref(m, "tabiclv2")
    w, sale = abre(tabla(60), [r])
    m.client.falla = api.ModelError("There is not enough memory.")
    corre(w)
    check("has failed and has no figures" in texto(w) and "not enough memory" in texto(w)
          and w.go_button.text() == "Try again what failed" and np.isnan(sale["scores"].X[0]).all()
          and "memory" in str(sale["scores"][0].metas[2]), "un fallo va aparte y no es un 0")
    check(not w.save_button.isEnabled() and "has failed" in w.why_note.text(), "y no se guarda")
    tres_vistas(w)
    w.send_report()
    m.client.falla = None
    corre(w)
    check(w.outcome.rows[0].metrics and "has failed" not in texto(w), "reintentar lo arregla")
    # datos con problemas
    d = tabla(60)
    with d.unlocked():
        d.Y[:5] = np.nan
    w.set_data(d)
    w.handleNewSignals()
    corre(w)
    check("5 rows without a target" in texto(w) and w.outcome.size == 55, "filas sin objetivo: se dicen")
    for nombre, malo in (("objetivo constante", 0), ("pocas filas", 1)):
        d = tabla(60 if not malo else 6)
        if not malo:
            with d.unlocked():
                d.Y[:] = 0
        w.set_data(d)
        w.handleNewSignals()
        w.evaluate()
        _qt.espera(w)
        check((w.Error.failure.is_shown() or w.trouble is not None) and w.outcome is None,
              nombre + ": se dice por qué no")
    w.set_data(tabla(60, 0))
    w.handleNewSignals()
    check(not w.Error.failure.is_shown(), "y con otros datos se quita")
    _qt.cierra(w)


def ajustes():
    m = usa("tabiclv2")
    r = ref(m, "tabiclv2")
    g = np.repeat(np.arange(12.), 5)
    paciente = DiscreteVariable("paciente", [str(i) for i in range(12)])
    d = tabla(60, extra=[(paciente, g)])
    w, sale = abre(d, [r], group="paciente")
    check(w.group_combo.currentText() == "paciente" and w.setup().group == "paciente", "por grupos")
    corre(w)
    check(all(not set(g[a]) & set(g[b]) for a, b in w.run.plan.cuts), "ningún paciente a los dos lados")
    for attr, valor in (("folds", 4), ("repeats", 2), ("seed", 3), ("group", "")):
        antes = getattr(w, attr)
        w._set(attr, valor)
        check(w.stale and w.go_button.text() == "Evaluate" and w.go_button.isEnabled()
              and not w.stale_note.isHidden(), "cambiar %s pide volver a evaluar" % attr)
        w._set(attr, antes)
        check(not w.stale and not w.go_button.isEnabled(), "y dejarlo como estaba, no")
    w.sample_check.setChecked(True)
    w.rows_spin.setValue(40)
    corre(w)
    check(w.outcome.size == 40 and "40 rows chosen at random out of 60" in texto(w), "con una muestra, y se dice")
    # lo que guarda el flujo
    guardado = dict(w.settingsHandler.pack_data(w))
    todo = json.dumps(guardado, default=str)
    check(os.path.expanduser("~") not in todo and carpeta() not in todo, "sin rutas en el flujo")
    # ajustes que no valen
    w2, _ = abre(d, [r], {"folds": 0, "repeats": "x", "seed": -4, "rows": None, "horizon": 1e9,
                          "device": 3, "main_classification": "rmse", "chart_kind": 1, "group": 7,
                          "targets": 5, "by": 3, "saved_model": {"a": 1}})
    corre(w2)
    check(w2.outcome.done > 0 and w2.main == "auc", "ajustes ilegibles: los de siempre")
    w3, _ = abre(d, [r], group="ya no está")
    corre(w3)
    check(w3.outcome.done == 3 and not w3.stale, "una columna que ya no está no estorba")
    for dispositivo in ("cpu", "gpu"):
        w3._set("device", dispositivo)
        corre(w3)
        pedido = [p for op, p, _ in m.client.pedidos if op == "predict"][-1]
        check(pedido.get("device") == dispositivo, "se pide %s" % dispositivo)
    _qt.cierra(w, w2, w3)


def guardar():
    m = usa("tabiclv2")
    a, b, c = familia(m)
    r, mio = ref(m, "tabiclv2"), api.ModelRef.of_manifest(m.store.get(c), m.catalog)
    d = tabla(60, metas=[StringVariable("nombre secreto")], m=np.array([["Ana"]] * 60, dtype=object))
    w, _ = abre(d, [r, mio])
    corre(w)
    avisos = []
    _shared.bus.changed.connect(lambda: avisos.append(1))
    check(w.which_combo.count() == 2 and w.save_button.isEnabled() and w.valid_button.isHidden()
          and w.repeat_button.isHidden(), "se puede guardar")
    w.save()
    check(evaluations.latest(m.store.get(r.version)).repeatable and avisos and not w.save_button.isEnabled()
          and "already saved" in w.why_note.text() and w.valid_button.isHidden(),
          "se apunta una vez, y un modelo descargado no se valida")
    w.main_combo.setCurrentIndex(1)
    w._other_main(1)
    check(w.save_button.isEnabled(), "con otra medida principal es otra evaluación")
    w._other_main(0)
    w.which_combo.setCurrentIndex(1)
    w.which_combo.activated.emit(1)
    check(w.save_button.isEnabled() and w.valid_button.isHidden(), "el otro aún no, ni se puede validar")
    w.save()
    guardada = evaluations.latest(m.store.get(c))
    check(not w.valid_button.isHidden() and
          ("does not show" in w.why_note.text()) == (not guardada.sure), "ya se puede validar")
    w.validate()
    check(m.store.get(c)["state"] == api.VALIDATED and w.valid_button.isHidden(), "validada")
    todo = json.dumps(m.store.get(c)["metrics"])
    check(not any(t in todo for t in ("x0", "secreto", "Ana", "/")), "ni nombres ni datos ni rutas")
    # repetir
    w.repeat()
    _qt.espera(w)
    check("it gives the same" in w.saved_note.text(), "repetida: lo mismo")
    w.which_combo.setCurrentIndex(0)
    w.which_combo.activated.emit(0)
    check("it gives the same" not in w.saved_note.text(), "lo repetido es de ese modelo")
    w.which_combo.setCurrentIndex(1)
    for otros, dice in ((tabla(60, semilla=7), "is not the data"), (tabla(60, 0), "is not the data"), (ondas(), None)):
        w.set_data(otros)
        w.handleNewSignals()
        w.which_combo.setCurrentIndex(1)
        w.repeat()
        _qt.espera(w)
        check((dice or "is not the data") in w.saved_note.text(), "con otros datos, se dice")
    w.set_data(d)
    w.handleNewSignals()
    w.which_combo.setCurrentIndex(1)
    pide = m.client._contesta
    m.client._contesta = lambda op, p, x: (lambda s: (s[0], {k: v[::-1] for k, v in s[1].items()}))(
        pide(op, p, x))
    w.repeat()
    _qt.espera(w)
    check("does not give the same" in w.saved_note.text(), "si sale otra cosa, se dice")
    m.client._contesta = pide
    _qt.cierra(w)


def viajar():
    """Guardar, exportar, borrar, importar y repetir: sale lo mismo."""
    m = usa("tabiclv2")
    base = base_libre(m)
    for clases in (2, 0):
        v = propia(m, "Mío ñ %d" % clases, 5 + clases, base["id"])
        mio = api.ModelRef.of_manifest(v, m.catalog)
        d = tabla(60, clases)
        w, _ = abre(d, [mio])
        corre(w)
        w.save()
        antes = m.store.get(mio.version)["metrics"][-1]
        ruta = os.path.join(carpeta(), "mio.fundmodel")
        m.export_version(mio.version, ruta)
        m.store.delete(mio.version)
        _shared.bus.changed.emit()
        w.repeat()
        check(w.task is None and not w.save_button.isEnabled(), "borrado: no se puede repetir ni guardar")
        nueva = m.import_version(ruta)
        w.set_model(0, api.ModelRef.of_manifest(nueva, m.catalog))
        w.handleNewSignals()
        leida = evaluations.latest(nueva)
        check(leida.imported and leida.metrics == antes["metrics"], "la evaluación viaja, como importada")
        check(w.valid_button.isHidden(), "y no basta para validarla")
        check(not w.repeat_button.isHidden(), "pero se puede repetir")
        w.repeat()
        _qt.espera(w)
        x = w.repeated[1]
        check(x.verdict == evaluate.SAME and all(f[1] == f[2] for f in x.rows), "tras el viaje, lo mismo")
        _qt.cierra(w)


def idiomas():
    m = usa("tabiclv2", "chronos-3-mini")
    for datos, key in ((tabla(60), "tabiclv2"), (tabla(60, 0), "tabiclv2"), (ondas(k=9), "chronos-3-mini")):
        w, _ = abre(datos, [ref(m, key)])
        corre(w)
        w.save()
        w.repeat()
        _qt.espera(w)
        ingles = {n: getattr(w, n).text() for n in ("result_note", "saved_note", "go_button", "legend")}
        switch_language("es")
        tres_vistas(w)
        check(all(getattr(w, n).text() != t for n, t in ingles.items() if t), "todo cambia de idioma")
        check(not any(p in texto(w) for p in ("the best", "Each ", "Improvement", "Learning"))
              and "mejor referencia" in texto(w), "sin restos en inglés")
        w.send_report()
        switch_language("en")
        _qt.cierra(w)


def medidas():
    """Que no ensanche la ventana ni deje de caber."""
    m = usa("tabiclv2", "chronos-3-mini")
    for lengua in ("en", "es"):
        i18n.set_language(lengua)
        for datos, key in ((tabla(60), "tabiclv2"), (ondas(k=3), "chronos-3-mini")):
            w, _ = abre(datos, [ref(m, key)])
            corre(w)
            w.show()
            for i in range(3):
                w.tabs.setCurrentIndex(i)
                _qt.eventos()
                check(w.minimumSizeHint().width() <= 960, "cabe: %d" % w.minimumSizeHint().width())
            # con el ancho mínimo, ninguna cifra se corta: si no cabe, se desplaza de lado
            w.resize(w.minimumSizeHint().width(), 480)
            w.tabs.setCurrentIndex(0)
            _qt.eventos()
            doc = QTextDocument()
            doc.setDefaultFont(w.result_note.font())
            como = QTextOption()
            como.setWrapMode(QTextOption.WrapMode.WordWrap)         # como corta QLabel
            doc.setDefaultTextOption(como)
            doc.setHtml(texto(w))
            doc.setTextWidth(w.result_note.contentsRect().width())
            check(doc.size().width() <= w.result_note.contentsRect().width() + 1, "sin cortar cifras")
            w.hide()
            _qt.cierra(w)
    i18n.set_language("en")


if __name__ == "__main__":
    for prueba in (vacio, tablas, orange, con_series, con_imagenes, parar, salidas, varios, fallos,
                   ajustes, guardar, viajar, idiomas, medidas):
        if len(sys.argv) == 1 or prueba.__name__ in sys.argv[1:]:
            prueba()
    runtime.use(None)
    fin()
