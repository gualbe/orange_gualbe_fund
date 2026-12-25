# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.

"""Ejecuta los workflows de ejemplo con el motor y los modelos de verdad, y contrasta las notas.

    PYTHONNOUSERSITE=1 /Applications/Orange.app/Contents/MacOS/python \\
        assets/ejecutar_ejemplos.py <almacén> [1 2 3 4 5]

El almacén es una carpeta que ya tiene el motor, TabICLv2, Chronos-3 mini y DINOv2 small (sin el
número de un ejemplo, los hace todos). Trabaja en una copia: no lo cambia. No usa la red. Hay que
repetirlo con el Python de Orange-Gualbe.app. ``tests/test_ejemplos.py`` comprueba lo demás: que
se abren sin motor ni modelos.
"""
import os
import re
import shutil
import socket
import subprocess
import sys

from generar_ejemplos import EJEMPLOS, files, lienzo

from orangecanvas.registry import set_global_registry

from orangecontrib.orange_gualbe_fund import api, runtime

fallos = 0


def check(bien, texto):
    global fallos
    print("  ✔" if bien else "  FAIL", texto, flush=True)
    fallos += not bien


def _sin_red(*_, **__):
    raise OSError("este guion no usa la red")


def copia(origen):
    destino = os.path.join(lienzo.temporal(), "almacen")
    if sys.platform != "darwin" or subprocess.run(["cp", "-Rc", origen, destino], check=False).returncode:
        shutil.copytree(origen, destino, dirs_exist_ok=True)
    return destino


def nodo(esquema, titulo):
    (n,) = [n for n in esquema.nodes if n.title == titulo]
    return esquema.widget_for_node(n)


def tabla(esquema, titulo, salida):
    return next(v for e in esquema.links
                if e.source_node.title == titulo and e.source_channel.name == salida
                for v in esquema.signal_manager.link_contents(e).values())


def limpio(html):
    return re.sub(r"\s+", " ", re.sub("<[^>]+>", " ", html)).strip()


def uno(esquema):
    explora = nodo(esquema, "Model Explorer")
    explora.show_reviewed("tabiclv2")
    lienzo.espera(esquema)
    explora.try_model()
    lienzo.espera(esquema, 300)
    print("   ", limpio(explora.trial_note.text()))
    check(bool(explora.trial_note.text()), "1: TabICLv2 se prueba con los datos")


def dos(esquema):
    ts = nodo(esquema, "Test and Score")
    ts.setAttribute(lienzo.Qt.WidgetAttribute.WA_DontShowOnScreen)
    ts.show()
    lienzo.espera(esquema, 300, calma=3)
    m, vistos = ts.score_table.model, {}
    titulos = [str(m.headerData(j, lienzo.Qt.Orientation.Horizontal)) for j in range(m.columnCount())]
    for i in range(m.rowCount()):
        fila = [m.data(m.index(i, j)) for j in range(m.columnCount())]
        vistos[str(fila[0])] = float(fila[titulos.index("RMSE")])
    print("   ", vistos)
    check(round(vistos["TabICLv2"], 1) == 2.7 and round(vistos["CatBoost"], 1) == 3.2,
          "2: los RMSE de la nota")


def tres(esquema):
    for titulo, pasos, series in (("Forecast CO2", 24, 1), ("Forecast sales", 14, 10)):
        w = nodo(esquema, titulo)
        lienzo.espera(esquema, 300)
        salida = tabla(esquema, titulo, "Forecast")
        print("   ", titulo, limpio(w.note.text()))
        check(len(salida) == pasos * series, "3: %s, %d pasos de %d series" % (titulo, pasos, series))
        if series == 1:
            errores = [round(f.values["mae"], 1) for f in w.outcome.scores]
            print("   ", errores)
            check(sorted(errores) == [.2, 1.9, 2.4], "3: el error de la nota")
        check(not lienzo.mensajes(w, "Error", "Warning"), "3: %s, sin avisos %s" % (
            titulo, lienzo.mensajes(w)))


def cuatro(esquema):
    lienzo.espera(esquema, 300)
    mira = nodo(esquema, "The other 48")
    resto = tabla(esquema, "12 with label", "Remaining Data")
    muestra = tabla(esquema, "12 with label", "Data Sample")
    modelo = tabla(esquema, "Logistic Regression", "Model")
    bien = int((modelo(resto) == resto.Y).sum())
    print("   ", limpio(nodo(esquema, "Foundation Embeddings").note.text()))
    check(len(muestra) == 12 and all((muestra.Y == k).sum() == 3 for k in range(4)),
          "4: tres etiquetas de cada clase")
    check((bien, len(resto)) == (46, 48), "4: acierta %d de %d" % (bien, len(resto)))
    check(len(mira.predictors) == 1, "4: Predictions tiene el modelo")


def cinco(esquema):
    entrena, mide = nodo(esquema, "Model Trainer"), nodo(esquema, "Foundation Evaluation")
    entrena.train()
    lienzo.espera(esquema, 600, calma=2)
    print("   ", limpio(entrena.verdict.text()), "|", limpio(entrena.result_note.text()))
    filas = {r.who.name: r.metrics["rmse"] for r in entrena.result.outcome().rows}
    d = entrena.result.gain()
    print("   ", filas, d)
    check([round(v, 2) for v in list(filas.values())[:2]] == [2.29, 2.46],
          "5: el error de la nota")
    check(not d.sure, "5: la mejora puede ser azar")
    check(nodo(esquema, "Model Registry").current["kind"] == api.OWN, "5: la versión está en "
          "Model Registry")
    mide.evaluate()
    lienzo.espera(esquema, 600, calma=2)
    print("   ", limpio(mide.result_note.text()))
    check(len([r for r in mide.outcome.rows if r.who.ref is not None and r.fair]) == 2,
          "5: Foundation Evaluation mide los dos con filas que no han visto")


if __name__ == "__main__":
    raiz = copia(os.path.abspath(sys.argv[1]))
    files.default_root = lambda: raiz
    set_global_registry(lienzo.REGISTRO)
    socket.socket.connect = _sin_red
    check(runtime.models().engine.status() == api.READY, "el motor está listo")
    for n, (ejemplo, hace) in enumerate(zip(EJEMPLOS, (uno, dos, tres, cuatro, cinco)), 1):
        if sys.argv[2:] and str(n) not in sys.argv[2:]:
            continue
        print(ejemplo["fichero"], flush=True)
        flujo, errores, _ = lienzo.abre(os.path.join(lienzo.CARPETA, ejemplo["fichero"]), 600)
        check(not errores, "se abre")
        hace(flujo)
        for w in map(flujo.widget_for_node, flujo.nodes):
            check(not lienzo.mensajes(w, "Error"), "sin errores en %s %s" % (
                w.name, lienzo.mensajes(w, "Error") or ""))
        check(not lienzo.EXCEPCIONES, "sin excepciones")
    runtime.models().close()
    print("OK" if not fallos else "FAIL: %d" % fallos, flush=True)
    lienzo.termina(1 if fallos else 0)
