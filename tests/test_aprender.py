# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Los modelos fundacionales como Learner y Model de Orange, con tablas e imágenes."""
import copy
import os
import pickle
import shutil
import threading

import numpy as np
from Orange.data import (ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table)
from Orange.evaluation import CA, CrossValidation, RMSE
from Orange.widgets.data.owcreateclass import ValueFromStringSubstring

from _util import carpeta, check, fin, lanza
from _modelos import fotos, ref, usa

from orangecontrib.orange_gualbe_fund import api, images, runtime, trial
from orangecontrib.orange_gualbe_fund.learner import FoundationLearner, Head, TableModel


def tablas():
    m = usa("tabiclv2")
    aprende = FoundationLearner(ref(m, "tabiclv2"))
    corazon, iris, casas = Table("heart_disease"), Table("iris"), Table("housing")
    check(np.isnan(corazon.X).any(), "(los datos de corazón tienen huecos y categóricas)")
    modelo = aprende(corazon)
    clase, p = modelo(corazon, modelo.ValueProbs)
    check(p.shape == (303, 2) and np.allclose(p.sum(axis=1), 1) and
          (clase == corazon.Y).mean() > .7, "clasifica con huecos y categóricas")
    pedido = m.client.pedidos[-1]
    check(pedido[1]["categorical"] == [i for i, a in enumerate(corazon.domain.attributes)
                                       if a.is_discrete], "dice al modelo cuáles son categóricas")
    check(np.isnan(pedido[2]["X_train"]).sum() == np.isnan(corazon.X).sum(),
          "y le deja los huecos: no los rellena por su cuenta")
    check(np.corrcoef(aprende(casas)(casas), casas.Y)[0, 1] > .8, "predice valores")
    check(isinstance(modelo(corazon[0]), float) or np.ndim(modelo(corazon[0])) == 0,
          "predice una fila suelta")
    check(len(modelo(corazon[:0])) == 0, "0 filas: 0 predicciones, sin llamar al modelo")

    # otro dominio al predecir
    otras = corazon.domain.attributes[::-1][:6]
    raro = corazon.transform(Domain(otras + (ContinuousVariable("sobra"),)))
    v = modelo(raro)
    check(len(v) == 303 and not np.isnan(v).any() and
          m.client.pedidos[-1][2]["X_test"].shape[1] == len(corazon.domain.attributes),
          "otro dominio: columnas que faltan, sobran y en otro orden")
    d = iris.domain.class_var
    girada = DiscreteVariable("iris", d.values[::-1])
    t = Table.from_numpy(Domain(iris.domain.attributes, girada), iris.X, 2 - iris.Y)
    check((aprende(iris)(t) == t.Y).mean() > .9, "clases en otro orden al predecir")

    # objetivo
    iris2 = iris.copy()
    with iris2.unlocked():
        iris2.Y[::3] = np.nan
    check(len(aprende(iris2).x) == 100, "las filas sin objetivo no enseñan")
    una = iris[:50]
    clase, p = aprende(una)(iris, 2)
    check((clase == 0).all() and p.shape == (150, 3), "una sola clase: siempre esa")
    with iris2.unlocked():
        iris2.Y[:] = np.nan
    lanza(api.ModelError, lambda: aprende(iris2), "ningún objetivo conocido", "at least two rows")
    lanza(api.ModelError, lambda: aprende(iris[:1]), "1 fila", "at least two rows")
    lanza(api.ModelError, lambda: aprende(iris[:0]), "0 filas", "at least two rows")
    lanza(ValueError, lambda: aprende(iris.transform(Domain([], d))), "sin atributos",
          "no features")
    check("no target" in aprende.incompatibility_reason(Domain(iris.domain.attributes)),
          "sin objetivo: Test & Score lo dice antes de calcular")
    dos = Domain(iris.domain.attributes[:2], iris.domain.attributes[2:])
    check("several targets" in aprende.incompatibility_reason(dos), "varios objetivos")
    metas = iris.transform(Domain(iris.domain.attributes[:2], d, iris.domain.attributes[2:]))
    aprende(metas)(metas)
    check(m.client.pedidos[-1][2]["X_train"].shape[1] == 2, "las metas no se usan para aprender")

    # límites
    def muchas(columnas, clases=2, filas=40):
        a = np.random.default_rng(0)
        dom = Domain([ContinuousVariable("x%d" % i) for i in range(columnas)],
                     DiscreteVariable("y", ["c%d" % i for i in range(clases)]))
        return Table.from_numpy(dom, a.normal(size=(filas, columnas)),
                                np.arange(filas) % clases)
    ancha = muchas(130)
    with runtime.listening() as oido:
        aprende(ancha)(ancha)
        aprende(ancha)(ancha)
    check([w.key for w in oido.warnings if "columns" in w.key] != [] and
          len(oido.warnings) == len({w.key for w in oido.warnings}),
          "más de 100 columnas: avisa, una vez, y predice")
    tabfm = usa("tabfm-1.1")
    f = FoundationLearner(ref(tabfm, "tabfm-1.1"))
    try:
        f(muchas(3, 14, 80))(muchas(3, 14, 80))
        avisos = trial.advice(tabfm.ficha("tabfm-1.1").limits, ref(tabfm, "tabfm-1.1"),
                              muchas(3, 14, 80))
        check(any("classes" in w.key for w in avisos), "más clases que el límite: se avisa antes")
    except api.ModelError as e:
        check("classes" in str(e), "más clases que el límite: error claro")


def evaluar():
    """Como Test & Score: diez particiones, varios modelos, copias y varios hilos."""
    m = usa("tabiclv2", "tabfm-1.1")
    iris = Table("iris")
    a, b = FoundationLearner(ref(m, "tabiclv2")), FoundationLearner(ref(m, "tabfm-1.1"))
    r = CrossValidation(k=10)(iris, [a, b])
    check(not any(r.failed) and min(CA(r)) > .9 and len(m.client.pedidos) == 20,
          "10 particiones con dos modelos")
    check(min(RMSE(CrossValidation(k=10)(Table("housing"), [a]))) < 7, "y con valores")
    rara = iris[list(range(0, 100)) + [120, 121]]       # una clase con dos filas
    r = CrossValidation(k=10, stratified=False)(rara, [a])
    check(not r.failed[0] and r.probabilities.shape == (1, 102, 3),
          "una clase que falta en alguna partición")
    copia = copy.deepcopy(a)
    check(copia.ref == a.ref and copia.name == a.name, "Test & Score Pro puede copiarlo")
    fallos = []

    def hilo():
        try:
            a(iris)(iris)
        except Exception as e:  # pylint: disable=broad-except
            fallos.append(e)
    hilos = [threading.Thread(target=hilo) for _ in range(6)]
    [h.start() for h in hilos]
    [h.join() for h in hilos]
    check(not fallos, "seis hilos a la vez")
    m.client.falla = api.WorkerDied("The engine closed unexpectedly ({}). Try again: it starts by "
                                    "itself.", "9")
    r = CrossValidation(k=2)(iris, [a])
    check(isinstance(r.failed[0], api.WorkerDied), "motor muerto: el modelo sale como fallido")
    m.client.falla = None
    check(not CrossValidation(k=2)(iris, [a]).failed[0], "y a la siguiente va bien")

    # cancelar a mitad
    m.client.tarda, parar = 5, threading.Event()
    threading.Timer(.1, parar.set).start()

    def predice():
        with runtime.listening(None, parar.is_set):
            a(iris)(iris)
    lanza(api.Cancelled, predice, "se para a mitad de una petición")


def guardar():
    m = usa("tabiclv2")
    iris = Table("iris")
    a = FoundationLearner(ref(m, "tabiclv2"))
    modelo = a(iris)
    b = pickle.dumps(modelo)
    check(len(b) < 40000 and b"safetensors" not in b and m.store.root.encode() not in b,
          "el modelo guardado lleva la referencia, no los pesos ni rutas (%d bytes)" % len(b))
    otro = pickle.loads(b)
    check(isinstance(otro, TableModel) and otro.ref == a.ref and
          np.array_equal(otro(iris), modelo(iris)), "se recupera y predice lo mismo")
    check(pickle.loads(pickle.dumps(a)).ref == a.ref, "el Learner también se guarda")
    estado = otro.__getstate__()
    lanza(api.ModelError, lambda: otro.__setstate__(dict(estado, fund_format=99)),
          "un formato más nuevo", "newer version")
    usa()                                     # otro ordenador, sin ese modelo
    lanza(api.ModelError, lambda: pickle.loads(b)(iris), "en un equipo sin el modelo, lo dice",
          "get it in Model Explorer")
    usa("tabiclv2", motor=api.MISSING)
    lanza(api.ModelError, lambda: pickle.loads(b)(iris), "y sin el motor", "engine")


def sin_ruta(modelo, escrito, base, t):
    """Los modelos guardados no dicen en qué carpeta estaban las imágenes."""
    def lleva(b):
        return any(p.encode() in b for p in (base, os.path.dirname(base)))
    check(not lleva(escrito) and lleva(pickle.dumps(t.domain)),
          "el modelo guardado no lleva la ruta de la carpeta")
    check(t.domain["image"].attributes["origin"] == base == modelo.domain["image"].attributes[
        "origin"], "y los datos y el modelo abiertos siguen como estaban")
    nueva = os.path.join(carpeta(), "otra")
    shutil.copytree(base, nueva)
    t2 = images.read_folder(nueva)
    check(np.allclose(pickle.loads(escrito)(t2, 1), modelo(t, 1)),
          "y predice con imágenes de otra carpeta")
    # una clase calculada con la columna de imágenes la lleva dentro
    clase = DiscreteVariable("c", ("gatos", "perros"), compute_value=ValueFromStringSubstring(
        t.domain["image"], ("gatos", "perros")))
    d = t.transform(Domain([], clase, t.domain.metas))
    b = pickle.dumps(modelo_de(d))
    check(lleva(pickle.dumps(Domain([clase]))) and not lleva(b) and
          (pickle.loads(b)(t2.transform(Domain([], None, t2.domain.metas))) == d.Y).all(),
          "tampoco dentro de otra columna")


def modelo_de(d):
    return FoundationLearner(ref(runtime.models(), "dinov2-small"))(d)


def tabla_de_imagenes():
    """Un modelo de tablas aprendido con lo que sale de Foundation Embeddings."""
    m = usa("tabiclv2")
    base = fotos()
    t = images.read_folder(base)
    x = np.random.default_rng(0).normal(size=(len(t), 3)) + t.Y[:, None] * 5
    d = Table.from_numpy(Domain([ContinuousVariable("e%d" % i) for i in range(3)],
                                t.domain.class_var, t.domain.metas), x, t.Y, t.metas)
    modelo = FoundationLearner(ref(m, "tabiclv2"))(d)
    b = pickle.dumps(modelo)
    otro = pickle.loads(b)
    check(base.encode() not in b and os.path.dirname(base).encode() not in b and
          otro.domain == modelo.domain and np.array_equal(otro(d, 1), modelo(d, 1)),
          "el de tablas tampoco lleva la ruta, y predice igual")


def con_imagenes():
    m = usa("dinov2-small")
    base = fotos()
    t = images.read_folder(base)
    check(t.domain.class_var.values == ("gatos ñ", "perros") and len(t) == 12 and
          t.domain["image"].attributes["type"] == "image", "una carpeta por clase, con tildes")
    a = FoundationLearner(ref(m, "dinov2-small"))
    modelo = a(t)
    check((modelo(t) == t.Y).all(), "aprende a distinguir las fotos")
    n = len(m.client.pedidos)
    r = CrossValidation(k=3)(t, [a])
    check(CA(r)[0] == 1 and len(m.client.pedidos) == n, "las particiones no repiten el cálculo")
    escrito = pickle.dumps(modelo)
    otro = pickle.loads(escrito)
    check(np.allclose(otro(t, 1), modelo(t, 1)), "se guarda y se recupera")
    sin_ruta(modelo, escrito, base, t)

    # al predecir, una rota queda sin predicción; al aprender, error que dice cuál
    rota = os.path.join(base, "perros", "rota ñ.png")
    with open(rota, "wb") as f:
        f.write(b"no es una imagen")
    t2 = images.read_folder(base)
    clase, p = modelo(t2, 2)
    mal = np.isnan(clase)
    check(mal.sum() == 1 and np.isnan(p[mal]).all() and (clase[~mal] == t2.Y[~mal]).all(),
          "la rota se queda sin predicción")
    lanza(api.ModelError, lambda: a(t2), "al aprender dice cuál es", "rota ñ.png")
    solo = t2[[i for i, f in enumerate(mal) if f]]
    check(np.isnan(modelo(solo)).all(), "si no se abre ninguna, todas sin predicción")
    valores = Table.from_numpy(Domain([], ContinuousVariable("v"), t.domain.metas),
                               np.empty((12, 0)), t.X.sum(axis=1) + t.Y * 5, t.metas)
    check(np.abs(a(valores)(valores) - valores.Y).max() < 1.5, "valores a partir de fotos")
    lanza(ValueError, lambda: a(Table("iris")), "datos sin imágenes", "no column with images")
    sola = Table.from_list(t.domain, [t[0]])
    check(len(modelo(sola)) == 1 and modelo(t[0]) == t.Y[0], "una foto suelta")

    # carpetas raras
    vacia = carpeta()
    lanza(api.ModelError, lambda: images.read_folder(vacia), "carpeta vacía", "no images")
    lanza(api.ModelError, lambda: images.read_folder(vacia + "/no"), "carpeta que no existe",
          "does not exist")
    d = Domain([], None, [StringVariable("url")])
    web = Table.from_numpy(d, np.empty((2, 0)), None, np.array(
        [["https://x.org/a.png"], [os.path.join(base, "perros", "foto 0 á.png")]], dtype=object))
    var = images.find_variable(web, "url")
    check(images.paths(web, var)[0] is None, "una dirección de internet no se descarga")
    x, fallos = images.embed(a.ref, images.paths(web, var))
    check(np.isnan(x[0]).all() and not np.isnan(x[1]).any() and [i for i, _ in fallos] == [0],
          "y sale como fallo, con su causa")


def cabeza():
    azar = np.random.default_rng(0)
    x = azar.normal(size=(60, 5))
    y = x[:, :3].argmax(axis=1).astype(float)
    h = Head.fit(x, y, 5)                                # las clases 3 y 4 no aparecen
    clase, p = h.predict(x)
    check(p.shape == (60, 5) and (p[:, 3:] == 0).all() and np.allclose(p.sum(axis=1), 1),
          "las clases que no se han visto quedan en 0")
    check((clase == y).mean() > .8, "y acierta")


def pruebas():
    """«Probar con mis datos»: siempre junto a sus referencias."""
    m = usa("tabiclv2", "dinov2-small")
    r = trial.run(ref(m, "tabiclv2"), Table("heart_disease"))
    check([s.reference for s in r.scores] == [False, True, True] and
          all(s.values["accuracy"] > .5 for s in r.scores) and r.rows == 303,
          "modelo, regresión logística y clase más frecuente")
    check(not np.isnan(r.values).any() and r.proba.shape == (303, 2),
          "cada fila tiene su predicción")
    r = trial.run(ref(m, "tabiclv2"), Table("housing"))
    check(r.scores[0].values["rmse"] < r.scores[2].values["rmse"], "valores: mejor que la media")
    r = trial.supervised(ref(m, "tabiclv2"), Table("housing"), limit=100)
    check(r.rows == 100 and r.total == 506, "con muchos datos usa una muestra y lo dice")
    vistas = []
    trial.run(ref(m, "tabiclv2"), Table("iris"), progress=lambda *a: vistas.append(a))
    check(vistas and vistas[-1][1] == vistas[-1][2], "cuenta cómo va")
    lanza(api.ModelError, lambda: trial.run(ref(m, "tabiclv2"), Table("iris")[:50]),
          "una sola clase", "same class")
    lanza(api.ModelError, lambda: trial.run(ref(m, "tabiclv2"), Table("iris")[48:52]),
          "muy pocas filas", "at least")
    r = trial.run(ref(m, "dinov2-small"), images.read_folder(fotos(n=8)))
    check(r.scores[0].values["accuracy"] == 1 and r.scores[1].reference, "con fotos")
    m.client.falla = api.WorkerError("The model failed: {}", "x")
    lanza(api.WorkerError, lambda: trial.run(ref(m, "tabiclv2"), Table("iris")),
          "un fallo del modelo no es un 0")


if __name__ == "__main__":
    for parte in (tablas, evaluar, guardar, con_imagenes, tabla_de_imagenes, cabeza, pruebas):
        print("-", parte.__name__)
        parte()
    fin()
