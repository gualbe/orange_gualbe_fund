# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Los widgets en un workflow de Orange, como en el lienzo: crear, conectar, medir, guardar
y volver a abrir. Los tests que crean el widget a mano no ven los fallos del lienzo."""
import io
import sys
import time
import traceback

import _qt
from _util import check, fin
from _modelos import usa

from AnyQt.QtWidgets import QDialog
from Orange.canvas.config import Config
from Orange.widgets.widget import OWWidget
from orangecanvas import config
from orangecanvas.registry import WidgetRegistry
from orangecanvas.scheme import SchemeLink, SchemeNode, compatible_channels
from orangecanvas.scheme.readwrite import scheme_load
from orangewidget.workflow.discovery import WidgetDiscovery
from orangewidget.workflow.widgetsscheme import WidgetsScheme

NUESTRO = "orangecontrib.orange_gualbe_fund"
MODULOS = ["_fuente", "Orange.widgets.data.owtable", "Orange.widgets.evaluate.owtestandscore",
           "Orange.widgets.evaluate.owpredictions"] + [NUESTRO + ".widgets.ow" + m for m in (
               "modelexplorer", "foundationlearner", "foundationforecaster",
               "foundationembeddings")]
try:
    import orangecontrib.timeseries.widgets.owmodelevaluation as _evalua
    import orangecontrib.timeseries.widgets.owlinechart as _lineas
    MODULOS += [_evalua.__name__, _lineas.__name__]
except ImportError:                             # Orange3-Timeseries es opcional
    _evalua = None
# lo que un widget de Orange redefine a propósito
A_PROPOSITO = {"Error", "Warning", "Information", "Inputs", "Outputs", "name", "description",
               "icon", "priority", "keywords", "settingsHandler", "sizeHint", "handleNewSignals",
               "onDeleteWidget", "send_report", "changeEvent"}
# (los de ``vars(k)`` incluyen los ajustes; los de ``vars(w)``, los atributos)


def main():
    errores = []

    def apunta(tipo, valor, traza):
        errores.append("".join(traceback.format_exception(tipo, valor, traza)))
    sys.excepthook = apunta             # lo que falla dentro de una señal de Qt acaba aquí

    config.set_default(Config())
    registro = WidgetRegistry()
    descubre = WidgetDiscovery(registro)
    for m in MODULOS:
        descubre.process_widget_module(m, category_name="Prueba")
    widgets = {w.qualified_name.rsplit(".", 1)[-1]: w for w in registro.widgets()}
    check(len(widgets) == len(MODULOS), "Orange descubre todos los widgets")

    def abre():
        s = WidgetsScheme()
        s.widget_manager.set_creation_policy(s.widget_manager.Immediate)
        return s

    def el(esquema, clase):
        return esquema.widget_for_node(next(
            n for n in esquema.nodes if n.description.qualified_name.endswith("." + clase)))

    def hasta(condicion, segundos=30):
        t = time.monotonic()
        while not condicion() and time.monotonic() - t < segundos:
            _qt.app.processEvents()
            time.sleep(.005)
        return condicion()

    s = abre()
    nodos = {k: SchemeNode(w) for k, w in widgets.items()}
    for n in nodos.values():
        s.add_node(n)
    check(not errores, "el lienzo crea los widgets sin errores")
    for de, salida, a, entrada in (
            ("OWFuente", "Data", "OWModelExplorer", "Data"),
            ("OWModelExplorer", "Catalogue", "OWTable", "Data"),
            ("OWModelExplorer", "Foundation Model", "OWFoundationLearner", "Foundation Model"),
            ("OWFuente", "Data", "OWFoundationLearner", "Data"),
            ("OWFuente", "Data", "OWTestAndScore", "Data"),
            ("OWFuente", "Data", "OWPredictions", "Data"),
            ("OWModelExplorer", "Foundation Model", "OWFoundationEmbeddings", "Foundation Model"),
            ("OWFoundationLearner", "Learner", "OWTestAndScore", "Learner"),
            ("OWFoundationLearner", "Model", "OWPredictions", "Predictors")):
        s.add_link(SchemeLink(nodos[de], nodos[de].output_channel(salida),
                              nodos[a], nodos[a].input_channel(entrada)))
    if _evalua is not None:
        de, a = nodos["OWFoundationForecaster"], nodos["OWModelEvaluation"]
        s.add_link(SchemeLink(de, de.output_channel("Time series model"),
                              a, a.input_channel("Time series model")))
        a = nodos["OWLineChart"]
        s.add_link(SchemeLink(de, de.output_channel("Forecast"), a, a.input_channel("Forecast")))
        check(True, "el lienzo deja llevar el modelo a Model Evaluation y el pronóstico a Line Chart")
    explora = el(s, "OWModelExplorer")
    check(hasta(lambda: explora.data is not None), "los datos llegan a Model Explorer")
    explora._picked("tabiclv2")
    explora.try_model()
    check(hasta(lambda: explora.task is None) and "Logistic" in explora.trial_note.text(),
          "Model Explorer prueba un modelo dentro del workflow")
    aprende, prueba = el(s, "OWFoundationLearner"), el(s, "OWTestAndScore")
    predice = el(s, "OWPredictions")
    check(hasta(lambda: aprende.outcome is not None) and aprende.given.key == "tabiclv2",
          "Foundation Learner usa el modelo elegido en Model Explorer")

    def evaluado():
        filas = list(prueba.learners.values())
        return len(filas) == 1 and filas[0].results is not None
    check(hasta(evaluado) and not list(prueba.learners.values())[0].results.value.failed[0],
          "Test & Score lo evalúa")
    check(hasta(lambda: predice.predictors and predice.predictors[0].results is not None and
                not isinstance(predice.predictors[0].results, str)), "Predictions lo usa")
    # parar Test & Score a mitad, como al cambiar los datos
    modelos.client.tarda = .5
    prueba._invalidate()
    prueba.commit()
    hasta(lambda: len(modelos.client.pedidos) > 60, 2)
    antes = time.monotonic()
    prueba.cancel()
    modelos.client.tarda = 0
    hasta(lambda: prueba._OWTestAndScore__task is None, 5)
    check(time.monotonic() - antes < 3, "Test & Score se puede parar a mitad")

    archivo = io.BytesIO()
    s.sync_node_properties()
    s.save_to(archivo, pretty=True, pickle_fallback=True)
    check(NUESTRO.encode() in archivo.getvalue(), "el workflow se guarda")
    archivo.seek(0)
    otro, fallos = abre(), []
    scheme_load(otro, archivo, registry=registro, error_handler=fallos.append)
    check(not fallos and len(otro.links) == len(s.links) and
          el(otro, "OWModelExplorer").chosen_key == "tabiclv2", "y se vuelve a abrir con sus ajustes")

    for clase in (c for c in widgets if NUESTRO in widgets[c].qualified_name):
        w = el(s, clase)
        propios = {n for k in type(w).__mro__ if k.__module__.startswith(NUESTRO)
                   for n in vars(k) if not n.startswith("__")}
        tapados = {n for n in propios if hasattr(OWWidget, n)} - A_PROPOSITO
        tapados |= {n for n in vars(w) if hasattr(QDialog, n)}
        check(not tapados, "%s no tapa nada de Qt ni de Orange %s" % (clase, sorted(tapados)))
    for e in errores:
        print(e)
    check(not errores, "ningún error en todo el recorrido")
    s.clear()
    otro.clear()
    _qt.eventos()


if __name__ == "__main__":
    try:
        modelos = usa("tabiclv2")
        main()
    except Exception:
        check(False, traceback.format_exc())      # main() cambia el excepthook
    fin()
