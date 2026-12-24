# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Foundation Learner: salidas, casos difíciles, parar, cambios a mitad y motor o modelo ausentes."""
import time

import numpy as np

import _qt
from _util import check, fin
from _modelos import fotos, ref, usa

from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table

from orangecontrib.orange_gualbe_fund import api, i18n, images
from orangecontrib.orange_gualbe_fund.widgets._shared import bus
from orangecontrib.orange_gualbe_fund.widgets.owfoundationlearner import OWFoundationLearner


def da(w, datos, modelo=None):
    w.set_data(datos)
    w.set_model(modelo)
    w.handleNewSignals()


def error(w):
    return str(w.Error.failure) if w.Error.failure.is_shown() else ""


def salidas():
    m = usa("tabiclv2")
    w, sale = _qt.abre(OWFoundationLearner)
    w.restart()
    check(sale["learner"].ref.key == "tabiclv2" and sale["model"] is None and not m.client.pedidos,
          "sin datos ni modelo conectado: sale el Learner del modelo por defecto")
    corazon = Table("heart_disease")
    da(w, corazon)
    check(_qt.espera(w) and not error(w), "calcula")
    t = sale["predictions"]
    nuevas = t.domain.metas[-3:]
    check([v.name for v in nuevas] == ["TabICLv2", "TabICLv2 (0)", "TabICLv2 (1)"] and
          len(t) == 303 and not np.isnan(t.metas.astype(float)).any(),
          "Predictions: clase y probabilidades de cada fila")
    check((t.get_column("TabICLv2") == t.Y).mean() == w.outcome[0].scores[0].values["accuracy"],
          "y son las que dan la medida que se enseña")
    check(sale["model"].name == "TabICLv2" and "Logistic regression" in w.note.text() and
          w.views.currentWidget() is w.matrix and w.matrix.counts.sum() == 303,
          "modelo, referencias y matriz de confusión")
    w.name_edit.setText("Mi modelo")
    w._renamed()
    _qt.espera(w)
    check(sale["learner"].name == sale["model"].name == "Mi modelo" and
          "Mi modelo" in sale["predictions"].domain, "con nombre propio")
    da(w, Table("housing"))
    _qt.espera(w)
    check(w.views.currentWidget() is w.scatter and sale["predictions"].domain.metas[-1].is_continuous,
          "valores: predicho frente a real")
    n = len(m.client.pedidos)
    w._evaluate_set(False)
    _qt.espera(w)
    check(sale["model"] is not None and sale["predictions"] is None and
          len(m.client.pedidos) == n, "sin probarlo, sale solo el modelo")
    w._evaluate_set(True)
    _qt.espera(w)
    w.set_data(None)
    w.handleNewSignals()
    check(sale["model"] is None and sale["predictions"] is None and w.outcome is None,
          "sin datos no quedan resultados viejos")
    w.send_report()
    _qt.cierra(w)


def casos():
    m = usa("tabiclv2")
    w, sale = _qt.abre(OWFoundationLearner)
    iris = Table("iris").copy()
    with iris.unlocked():
        iris.Y[::10] = np.nan
    da(w, iris)
    _qt.espera(w)
    t = sale["predictions"]
    check(not np.isnan(t.get_column("TabICLv2")).any() and w.outcome[0].rows == 135,
          "objetivo desconocido: se predice con las conocidas, y no cuenta para la medida")
    for datos, trozo, que in (
            (iris[:0], "", "0 filas"), (iris[1:2], "", "1 fila"),
            (Table("iris")[:50], "same class", "una sola clase"),
            (iris.transform(Domain([], iris.domain.class_var)), "no features", "sin atributos"),
            (iris.transform(Domain(iris.domain.attributes)), "no target", "sin objetivo"),
            (iris.transform(Domain(iris.domain.attributes[:2], iris.domain.attributes[2:])),
             "several targets", "varios objetivos"),
            (iris[::10], "known target", "ningún objetivo conocido")):
        da(w, datos)
        check(_qt.espera(w) and error(w) and trozo in error(w) and sale["predictions"] is None
              and w.outcome is None, "%s: %s" % (que, error(w)))
    da(w, Table("iris")[:50])
    _qt.espera(w)
    check(sale["model"] is not None, "con una sola clase hay modelo aunque no se pueda medir")
    azar = np.random.default_rng(0)
    ancha = Table.from_numpy(Domain([ContinuousVariable("x%d" % i) for i in range(130)],
                                    DiscreteVariable("y", ("a", "b"))),
                             azar.normal(size=(60, 130)), np.arange(60) % 2)
    da(w, ancha)
    check(w.Warning.note.is_shown() and "columns" in str(w.Warning.note),
          "más de 100 columnas: avisa antes de calcular")
    _qt.espera(w)
    chocan = iris.transform(Domain(iris.domain.attributes, iris.domain.class_var,
                                   [StringVariable("TabICLv2")]))
    da(w, chocan)
    _qt.espera(w)
    check("TabICLv2 (1)" in sale["predictions"].domain or
          len(sale["predictions"].domain.metas) == 5, "una columna que ya se llama como el modelo")
    w.rows = "quick"
    from orangecontrib.orange_gualbe_fund import trial
    antes, trial.SAMPLE = trial.SAMPLE, 60
    da(w, Table("iris"))
    _qt.espera(w)
    trial.SAMPLE = antes
    v = sale["predictions"].get_column("TabICLv2")
    check(np.isfinite(v).sum() == 60 and "60 of 150" in w.note.text(),
          "con una muestra, el resto queda sin predicción y se dice")
    # modelo que no vale
    da(w, Table("iris"), ref(m, "chronos-3-mini"))
    check("time series" in error(w), "un modelo de series: %s" % error(w))
    _qt.cierra(w)


def cambios():
    m = usa("tabiclv2")
    w, sale = _qt.abre(OWFoundationLearner)
    m.client.tarda = 10
    da(w, Table("iris"))
    check(not w.stop_button.isHidden(), "se puede parar")
    _qt.eventos(20)
    w.stop()
    check(w.task is None and w.outcome is None and sale["predictions"] is None and
          not w.go_button.isHidden(), "al parar no queda nada a medias")
    w.restart()
    _qt.eventos(20)
    m.client.tarda = 0
    da(w, Table("housing"))
    _qt.espera(w)
    check(len(sale["predictions"]) == 506 and sale["model"].domain == Table("housing").domain,
          "otros datos a mitad: solo salen los de los nuevos")
    m.client.falla = api.WorkerDied(
        "The engine closed unexpectedly ({}). Try again: it starts by itself.", "9")
    w.restart()
    _qt.espera(w)
    check("closed unexpectedly" in error(w) and w.outcome is None and
          sale["predictions"] is None, "motor muerto: error con su causa")
    m.client.falla = None
    w.restart()
    _qt.espera(w)
    check(not error(w) and w.outcome is not None, "y al repetir va bien")
    # borrar el modelo desde otro widget
    m.store.delete(m.ficha("tabiclv2").version_id)
    bus.changed.emit()
    check(sale["learner"] is None and sale["model"] is None and not w.model_box.box.isHidden(),
          "si se borra el modelo, deja de salir y ofrece descargarlo")
    w.model_box.box.go()
    fin_ = time.monotonic() + 10
    while w.outcome is None and time.monotonic() < fin_:
        _qt.eventos(1)
        time.sleep(.003)
    check(sale["learner"] is not None and w.outcome is not None,
          "al acabar la descarga calcula solo")
    m.client.tarda = 10
    w.restart()
    _qt.eventos(20)
    t = time.monotonic()
    _qt.cierra(w)
    check(time.monotonic() - t < 2, "cerrar a mitad no espera")


def ausentes():
    m = usa(motor=api.MISSING)
    ajustes = {"saved_model": ref(m, "tabfm-1.1").to_dict()}
    w, sale = _qt.abre(OWFoundationLearner, ajustes)
    da(w, Table("iris"))
    check(sale["learner"] is None and not m.engine.llamadas and not m.bajadas and
          w.model_box.ref.key == "tabfm-1.1" and "Research only" in w.model_box.note.text(),
          "un flujo en un equipo sin motor ni modelo: no descarga nada y dice lo que falta")
    check("not ready" in w.note.text(), "también en el centro")
    guardado = w.settingsHandler.pack_data(w)
    check(m.store.root not in str(guardado) and len(str(guardado)) < 1500, "ajustes pequeños")
    _qt.cierra(w)


def con_fotos():
    m = usa("dinov2-small", "tabiclv2")
    w, sale = _qt.abre(OWFoundationLearner)
    t = images.read_folder(fotos())
    da(w, t)
    _qt.espera(w)
    check(w.model_box.ref.key == "dinov2-small" and not error(w) and
          w.outcome[0].scores[0].values["accuracy"] == 1, "una carpeta de fotos: modelo de imágenes")
    check(len(m.client.pedidos) == 1, "cada foto se representa una sola vez")
    check(w.image_combo.isHidden(), "con una sola columna de imágenes no pregunta cuál")
    da(w, Table("zoo"))
    _qt.espera(w)
    check(w.model_box.ref.key == "tabiclv2" and
          {r.data for r in w.model_box.options} == {api.TABLE},
          "una tabla con nombres en texto no se toma por fotos")
    i18n.set_language("es")
    w.retranslate_dynamic()
    check("Regresión logística" in w.note.text(), "español")
    i18n.set_language("en")
    _qt.cierra(w)


if __name__ == "__main__":
    for parte in (salidas, casos, cambios, ausentes, con_fotos):
        print("-", parte.__name__)
        parte()
    fin()
