# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Hace de verdad los ejercicios del manual, guarda sus capturas e imprime sus cifras.

    python ejercicios.py CARPETA_DE_CAPTURAS ALMACÉN [0 1 2 3 4 5 6 7 8 9 p]    (con el Python de Orange)

El 0 son las pantallas de quien aún no tiene nada instalado; el 7 incluye los ejercicios
9 y 10; el 9 es la ampliación del 8, y p, el programa del apéndice. ALMACÉN es
una carpeta con el motor y los modelos libres que se usan (preparar.py); se trabaja con una copia.
"""
import os
import runpy
import sys

from lienzo import DATA, MODELO, Flujo, almacen, dato, ejemplos, foto, limpio, mensajes, pausa, termina

from AnyQt.QtWidgets import QTreeWidgetItemIterator

from orangecontrib.orange_gualbe_fund import api, runtime

CATBOOST = 3                               # cuarto método de Gradient Boosting
Qt = ejemplos.Qt


def otro(origen=sys.argv[2]):
    """Empieza de nuevo con otra copia del almacén, como si fuera otro ordenador."""
    runtime.models().close()
    almacen(origen)
    runtime.use(None)


def di(titulo, *textos):
    print("%s:" % titulo, *(limpio(t) if isinstance(t, str) else t for t in textos), flush=True)


def comprueba(f, ts):
    """Los resultados de Test and Score, que solo calcula con la ventana abierta."""
    ts.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    ts.show()
    f.espera(calma=3)
    m = ts.score_table.model
    for i in range(m.rowCount()):
        print("  ", {str(m.headerData(j, Qt.Orientation.Horizontal)): m.data(m.index(i, j))
                     for j in range(m.columnCount())}, flush=True)


def cero():
    """Sin motor ni modelos."""
    f = Flujo()
    f.archivo("f", "heart_disease.tab")
    me, fl = f.pon("me", "ME"), f.pon("fl", "FL")
    f.une(("f", DATA, "me", DATA), ("f", DATA, "fl", DATA))
    me.show_reviewed("tabiclv2")
    f.espera()
    foto(me, "cap2_explorer")
    foto(fl, "cap2_learner")
    di("falta", *[n.text() for n in fl.model_box.box.findChildren(type(fl.note))])
    for clave in ("tabpfn-3", "dinov3-vit-small"):
        me.show_reviewed(clave)
        f.espera()
        foto(me, "cap3_" + clave)


def uno():
    f = Flujo()
    f.archivo("f", "heart_disease.tab")
    me = f.pon("me", "ME")
    f.une(("f", DATA, "me", DATA))
    me.show_reviewed("tabiclv2")
    f.espera()
    foto(me, "ej1_antes")
    me.look_inside()
    f.espera()
    foto(me, "ej1_dentro")
    me.try_model()
    f.espera()
    foto(me, "ej1_prueba")
    di("prueba", me.trial_note.text())


def dos():
    f = Flujo()
    f.archivo("f", "housing.tab")
    fl = f.pon("fl", "FL")
    f.pon("gb", "GB", method_index=CATBOOST)
    ts = f.pon("ts", "TS", resampling=0, n_folds=2)
    f.une(("f", DATA, "fl", DATA))
    foto(fl, "ej2_fl")
    di("Foundation Learner", fl.note.text())
    f.une(("f", DATA, "ts", DATA), ("fl", "Learner", "ts", "Learner"), ("gb", "Learner", "ts", "Learner"))
    comprueba(f, ts)
    foto(ts, "ej2_ts", (980, 460))
    # reto: con pocas filas, y medido con su prueba
    f = Flujo()
    f.archivo("f", "housing.tab")
    f.pon("s", "Sampler", sampling_type=1, sampleSizeNumber=60)
    f.pon("fl", "FL")
    f.pon("gb", "GB", method_index=CATBOOST)
    ts, fe = f.pon("ts", "TS", resampling=0, n_folds=2), f.pon("fe", "FE")
    f.une(("f", DATA, "s", DATA), ("s", "Data Sample", "ts", DATA), ("s", "Data Sample", "fe", DATA),
          ("fl", "Learner", "ts", "Learner"), ("gb", "Learner", "ts", "Learner"))
    print("reto: con 60 casas")
    comprueba(f, ts)
    fe.evaluate()
    f.espera()
    di("evaluación con 60 casas", fe.result_note.text())


def tres():
    f = Flujo()
    f.archivo("f", "heart_disease.tab")
    fe = f.pon("fe", "FE")
    f.une(("f", DATA, "fe", DATA))
    foto(fe, "ej3_antes")
    di("antes", fe.time_note.text())
    fe.evaluate()
    f.espera()
    foto(fe, "ej3_resultado")
    di("resultado", fe.result_note.text())
    fe.tabs.setCurrentIndex(1)
    foto(fe, "ej3_grafico")
    di("gráfico", fe.legend.text())
    fe.tabs.setCurrentIndex(2)
    fe.save()
    f.espera()
    fe.repeat()
    f.espera()
    foto(fe, "ej3_guardada")
    di("guardada", fe.saved_note.text())
    # reto: ¿y con housing?
    f = Flujo()
    f.archivo("f", "housing.tab")
    fe = f.pon("fe", "FE")
    f.une(("f", DATA, "fe", DATA))
    fe.evaluate()
    f.espera()
    di("reto, housing", fe.result_note.text())


def cuatro():
    f = Flujo()
    f.archivo("f", "co2-mauna-loa.tab")
    ff = f.pon("ff", "FF", horizon=24)
    f.pon("t", "Table")
    f.une(("f", DATA, "ff", "Time series"), ("ff", "Forecast", "t", DATA))
    foto(ff, "ej4_co2")
    di("80 %", ff.note.text())
    ff.chart.getPlotItem().getViewBox().setXRange(*_ultimos(ff, 72), padding=0)
    foto(ff, "ej4_cerca")
    t = f.salida("ff", "Forecast")
    print(t.domain, t[0], t[-1], sep="\n")
    f2 = Flujo()
    f2.archivo("f", "co2-mauna-loa.tab")
    ff = f2.pon("ff", "FF", horizon=120)
    f2.une(("f", DATA, "ff", "Time series"))
    di("reto, 120 meses", ff.note.text())
    foto(ff, "ej4_reto")


def _ultimos(ff, pasos):
    """El tramo del gráfico con los últimos ``pasos`` conocidos y el pronóstico."""
    (x0, x1), _ = ff.chart.getPlotItem().getViewBox().childrenBounds()
    todos = len(ff.found.many.series[0].values) + ff.horizon
    return x1 - (x1 - x0) * (pasos + ff.horizon) / todos, x1


def cinco():
    f = Flujo()
    f.archivo("f", "shop-sales.tab")
    ff = f.pon("ff", "FF", horizon=14, targets=["sales"], group="shop", covariates=["promotion"])
    f.une(("f", DATA, "ff", "Time series"))
    foto(ff, "ej5_con")
    di("con promociones", ff.note.text())
    f = Flujo()
    f.archivo("f", "shop-sales.tab")
    ff = f.pon("ff", "FF", horizon=14, targets=["sales"], group="shop", covariates=[])
    f.une(("f", DATA, "ff", "Time series"))
    foto(ff, "ej5_sin")
    di("sin promociones", ff.note.text())
    # reto: ¿se mantiene al medir con varios cortes?
    f = Flujo()
    f.archivo("f", "shop-sales.tab")
    fe = f.pon("fe", "FE", horizon=14, targets=["sales"], by="shop", origins=5)
    f.une(("f", DATA, "fe", DATA))
    fe.evaluate()
    f.espera()
    foto(fe, "ej5_evaluacion")
    di("evaluación", fe.result_note.text())


def dibujos():
    return dict(folder={"name": "drawings", "key": "", "inside": "drawings"})


def seis():
    for etiquetas in (12, 4, 24):
        f = Flujo()
        em = f.pon("em", "EM", **dibujos())
        f.espera()
        f.pon("s", "Sampler", sampling_type=1, sampleSizeNumber=etiquetas, stratify=True, use_seed=True)
        f.pon("lr", "LR")
        p = f.pon("p", "Pred")
        f.une(("em", "Embeddings", "s", DATA), ("s", "Data Sample", "lr", DATA),
              ("s", "Remaining Data", "p", DATA), ("lr", "Model", "p", "Predictors"))
        resto, modelo = f.salida("s", "Remaining Data"), f.salida("lr", "Model")
        print(etiquetas, "etiquetas: acierta", int((modelo(resto) == resto.Y).sum()), "de", len(resto))
        if etiquetas == 12:
            foto(em, "ej6_mapa")
            di("mapa", em.note.text())
            f.pon("cm", "CM")
            foto(p, "ej6_pred", (980, 520))


def _entrena(f, clave):
    mt = f.w(clave)
    mt.train()
    f.espera()
    di(clave, mt.verdict.text(), mt.result_note.text(), mt.remarks.text())
    return mt


def siete_a_diez():
    f = Flujo()
    f.archivo("f", "housing.tab")
    a = f.pon("a", "MT", "Trainer A")
    f.une(("f", DATA, "a", DATA))
    foto(a, "ej7_antes")
    di("antes", a.time_note.text())
    _entrena(f, "a")
    foto(a, "ej7_resultado")
    a.tabs.setCurrentIndex(0)
    foto(a, "ej7_curva")
    v1 = a.trained.manifest["id"]

    # bien medido: con lo apartado. Mal medido: con todo
    fe = f.pon("bien", "FE")
    me = f.pon("me", "ME", chosen_model=_ref("tabiclv2"))
    f.une(("a", "Held-out Data", "bien", DATA), ("me", MODELO, "bien", MODELO),
          ("a", MODELO, "bien", MODELO))
    fe.evaluate()
    f.espera()
    foto(fe, "ej7_bien")
    di("con lo apartado", fe.result_note.text())
    mal = f.pon("mal", "FE")
    f.une(("f", DATA, "mal", DATA), ("a", MODELO, "mal", MODELO))
    mal.evaluate()
    f.espera()
    foto(mal, "ej7_mal")
    di("con todo", mal.result_note.text(), mal.models_note.text(), mensajes(mal))

    print("— 9 —")
    b = f.pon("b", "MT", "Trainer B", mode=api.LAST)
    f.une(("f", DATA, "b", DATA))
    _entrena(f, "b")
    v2 = b.trained.manifest["id"]
    f.une(("b", MODELO, "bien", MODELO))
    fe.evaluate()
    f.espera()
    foto(fe, "ej9_dos")
    di("las dos versiones", fe.result_note.text())
    fe.tabs.setCurrentIndex(2)
    for v in (v1, v2):
        dato(fe.which_combo, v)
        fe.save()
        f.espera()
        fe.validate()
        f.espera()
    foto(fe, "ej9_guardada")
    di("guardada", fe.saved_note.text())
    mr = f.pon("mr", "MR")
    for v in (v1, v2):
        _elige(mr, v)
        mr.activate()
        f.espera()
    foto(mr, "ej9_activa")
    di("activa", mr.summary.text(), mr.state_note.text())
    mr.go_back()
    f.espera()
    foto(mr, "ej9_vuelta")
    di("vuelta", mr.state_note.text(), mr.said and str(mr.said))
    for i, cual in enumerate(("detalles", "comparar", "espacio")):
        mr.tabs.setCurrentIndex(i)
        if i == 1:
            dato(mr.other, v2)
        f.espera()
        foto(mr, "ej9_" + cual)
    di("comparar", mr.compared.text())
    di("espacio", mr.space_note.text())

    print("— 10 —")
    mr.tabs.setCurrentIndex(0)
    fichero = os.path.join(ejemplos.temporal(), "TabICLv2-ajustado-v1.fundmodel")
    _elige(mr, v1)
    mr.export_to(fichero)
    f.espera()
    foto(mr, "ej10_exportado")
    di("exportado", mr.file_note.text(), "%.0f MB" % (os.path.getsize(fichero) / 1e6))
    otro()
    f = Flujo()
    mr = f.pon("mr", "MR")
    f.espera()
    mr.import_from(fichero)
    f.espera()
    foto(mr, "ej10_importado")
    di("importado", mr.file_note.text(), mr.details.text())


def _ref(clave):
    return api.ModelRef.of_entry(runtime.models().catalog.get(clave)).to_dict()


def _elige(mr, version):
    it = QTreeWidgetItemIterator(mr.tree)
    while it.value() is not None:
        if it.value().data(0, Qt.ItemDataRole.UserRole) == version:
            mr.tree.setCurrentItem(it.value())
            pausa(.3)
            return
        it += 1
    raise LookupError(version)


def ocho():
    f = Flujo()
    f.pon("em", "EM", **dibujos())
    f.espera()
    md, mt = f.pon("md", "MD", what="convolution"), f.pon("mt", "MT")
    f.une(("em", "Embeddings", "md", DATA), ("em", "Embeddings", "mt", DATA))
    foto(md, "ej8_diseno")
    di("diseño", md.numbers_note.text(), md.trouble_note.text())
    f.une(("md", "Model Design", "mt", "Model Design"))
    foto(mt, "ej8_antes")
    di("antes", mt.time_note.text(), mt.note.text())
    _entrena(f, "mt")
    foto(mt, "ej8_resultado")
    mt.tabs.setCurrentIndex(0)
    foto(mt, "ej8_curva")
    fe = f.pon("fe", "FE")
    f.une(("mt", "Held-out Data", "fe", DATA), ("mt", MODELO, "fe", MODELO))
    di("evaluación", fe.time_note.text(), mensajes(fe))


def nueve():
    """La ampliación del ejercicio 8: un modelo de tablas desde cero, que tarda unos minutos."""
    f = Flujo()
    f.archivo("f", "heart_disease.tab")
    md, mt = f.pon("md", "MD", what="table"), f.pon("mt", "MT")
    f.une(("f", DATA, "md", DATA), ("f", DATA, "mt", DATA), ("md", "Model Design", "mt", "Model Design"))
    foto(md, "ej8_tabla")
    di("diseño", md.numbers_note.text())
    _entrena(f, "mt")
    foto(mt, "ej8_tabla_resultado")


def programa():
    """El programa del apéndice, tal cual."""
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "apendice_python.py"))


if __name__ == "__main__":
    partes = {"0": cero, "1": uno, "2": dos, "3": tres, "4": cuatro, "5": cinco, "6": seis,
              "7": siete_a_diez, "8": ocho, "9": nueve, "p": programa}
    for n in sys.argv[3:] or partes:
        print("═══", n, flush=True)
        otro(None if n == "0" else sys.argv[2])
        partes[n]()
    termina()
