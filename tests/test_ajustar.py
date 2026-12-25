# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Entrenar con tablas de Orange sin fugas: el reparto, lo que ya se vio y la medida final.

``test_ajustar.py [parte…]`` lanza solo esas partes.
"""
from _util import carpeta, check, fin, lanza

import base64
import json
import os
import sys
import time
import zipfile
from types import SimpleNamespace

import numpy as np
from Orange.data import (ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table,
                         TimeVariable)
from Orange.evaluation import CrossValidation, TestOnTestData

from _modelos import fotos, ref, usa
from orangecontrib.orange_gualbe_fund import (api, evaluate, fitting, forecaster, images, known,
                                              runtime, scores, series, trial)
from orangecontrib.orange_gualbe_fund.core import seen
from orangecontrib.orange_gualbe_fund.core.cancel import Cancelled
from orangecontrib.orange_gualbe_fund.core.design import Design
from orangecontrib.orange_gualbe_fund.core.reference import ModelRef
from orangecontrib.orange_gualbe_fund.learner import FoundationLearner

POCO = (("steps", 20), ("every", 5))


def tabla(n=200, clases=3, semilla=0):
    g = np.random.default_rng(semilla)
    x = np.column_stack([g.normal(size=(n, 4)), g.integers(0, 3, n)])
    y = np.digitize(x[:, 0] + .3 * g.normal(size=n), np.linspace(-1, 1, clases - 1)) \
        if clases else 40 * x[:, 0] + g.normal(size=n)
    cv = DiscreteVariable("y", ["c%d" % i for i in range(clases)]) if clases \
        else ContinuousVariable("y")
    a = [ContinuousVariable("x%d" % i) for i in range(4)] + [DiscreteVariable("k", ("a", "b", "c"))]
    return Table.from_numpy(Domain(a, cv, [DiscreteVariable("quien", [
        "p%d" % i for i in range(20)])]), x, y, (np.arange(n) % 20).reshape(-1, 1).astype(object))


def ajuste(m, datos, setup=None, diseno=None, validacion=None):
    d = diseno or Design.tune(ref(m, "tabiclv2"))
    return fitting.Fitting.make(d, datos, setup or fitting.Setup(recipe=POCO), validacion)


def version(m, t):
    return ModelRef.of_manifest(t.manifest, m.catalog)


def reparto():
    m = usa("tabiclv2")
    d = tabla()
    f = ajuste(m, d)
    aprende, valida, aparta = f.counts()
    check(aprende + valida + aparta == 200 and 35 <= aparta <= 45 and 20 <= valida <= 32,
          "aprender, validar y apartar: %s" % (f.counts(),))
    check(len(f.held_out()) == aparta and f.held_out().domain == d.domain
          and "held out" in f.held_out().name, "lo apartado, con todas sus columnas")
    a = f.order.arrays
    check(len(a["X"]) == aprende and len(a["X_val"]) == valida and np.isnan(a["X"]).sum() == 0
          and f.order.params["classes"] == 3, "cada parte por su lado")
    check(ajuste(m, d).key == f.key and ajuste(m, d, fitting.Setup(seed=1, recipe=POCO)).key != f.key
          and (ajuste(m, d).parts == f.parts).all(), "repetirlo reparte igual")

    g = ajuste(m, d, fitting.Setup(group="quien", recipe=POCO))
    quien = d.metas[:, 0].astype(int)
    partes = [set(quien[g.parts == k]) for k in (0, 1, 2)]
    check(all(partes) and not (partes[0] & partes[1] or partes[0] & partes[2] or partes[1] & partes[2]),
          "con grupo, cada persona va a una sola parte")
    doble = Table.concatenate([d, d], ignore_domains=True)
    p = ajuste(m, doble).parts
    check((p[:200] == p[200:]).all(), "las filas repetidas van juntas")
    with d.unlocked():
        d.metas[:, 0] = 0
    lanza(api.ModelError, lambda: ajuste(m, d, fitting.Setup(group="quien", recipe=POCO)),
          "un solo grupo: no hay con qué validar")

    d = tabla()
    mitad = ajuste(m, d[:150], validacion=d[150:])
    check(mitad.counts()[1] == 50 and len(mitad.order.arrays["X_val"]) == 50, "validación aparte")
    otra = ajuste(m, d[:150], validacion=d[120:])
    check(otra.counts()[1] == 50 == len(otra.order.arrays["y_val"])
          and any(str(n).startswith("30 rows of the validation") for n in otra.notes),
          "las de validación que ya están en los datos no sirven para parar, y se dice")
    lanza(api.ModelError, lambda: ajuste(m, d, validacion=d[:50]), "si están todas, se niega")
    lanza(api.ModelError, lambda: ajuste(m, d[:150], validacion=d[150:155]), "validación escasa",
          "validation data has too few")
    nada = ajuste(m, d, fitting.Setup(apart=0, recipe=POCO))
    check(nada.held_out() is None and nada.counts()[2] == 0, "sin apartar nada")

    # dos filas iguales con un hueco en el mismo sitio también son la misma fila
    for texto, columna, valores in (("un hueco en un número", 1, (np.nan, np.nan)),
                                    ("un hueco en una categoría", 4, (np.nan, np.nan)),
                                    ("0 y -0", 2, (0., -0.))):
        for cuantas in (200, 60):
            una, otra = tabla(), tabla()
            for t, v in zip((una, otra), valores):
                with t.unlocked():
                    t.X[:cuantas, columna] = v
            p = ajuste(m, Table.concatenate([una, otra], ignore_domains=True)).parts
            check((p[:200] == p[200:]).all() and len(set(p)) == 3,
                  "van juntas con %s en %d filas" % (texto, cuantas))
            lanza(api.ModelError, lambda a=una, b=otra: ajuste(m, a, validacion=b),
                  "y no valen para validar, con " + texto, "also in the data")
    # un hueco en otro sitio, u otro valor, es otra fila
    x = np.array([[1, np.nan], [np.nan, 1], [1, np.nan], [1, 0], [1, -0.], [np.nan, np.nan]])
    x[2, 1] = np.frombuffer(np.uint64(0xfff8000000000123).tobytes())[0]
    check(list(fitting._same_rows(x)) == [fitting._same_rows(x)[i] for i in (0, 1, 0, 3, 3, 5)]
          and len(set(fitting._same_rows(x))) == 4, "solo son iguales las que lo son")

    # valores que ningún modelo admite
    for valor in (np.inf, -np.inf, 1e300):
        mala = tabla()
        with mala.unlocked():
            mala.X[5, 2] = valor
        lanza(api.ModelError, lambda t=mala: ajuste(m, t), "infinito en los datos", "x2")
        lanza(api.ModelError, lambda t=mala: ajuste(m, tabla(semilla=5), validacion=t),
              "y en los de validación", "validation data, in: x2")
    mala = tabla(clases=0)
    with mala.unlocked():
        mala.Y[7] = np.inf
    lanza(api.ModelError, lambda: ajuste(m, mala), "o en el objetivo", "in: y")

    # casos raros
    with d.unlocked():
        d.X[::3, 1], d.X[:, 2] = np.nan, 7
        d.Y[:10] = np.nan
    f = ajuste(m, d)
    check(f.order.arrays["X"].shape[1] == 5 and np.isnan(f.order.arrays["X"]).any()
          and sum(f.counts()) == 190 and (f.parts == -1).sum() == 10, "huecos, constantes y sin objetivo")
    d = tabla()
    with d.unlocked():
        d.Y[d.Y == 2] = 1
        d.Y[:2] = 2
    f = ajuste(m, d)
    check(any("fewer than three" in str(n) and "c2" in str(n) for n in f.notes), "clase con dos casos")
    lanza(api.ModelError, lambda: ajuste(m, tabla(20)), "muy pocas filas", "too few rows")
    sola = tabla()
    with sola.unlocked():
        sola.Y[:] = 1
    lanza(api.ModelError, lambda: ajuste(m, sola), "una sola clase")
    lanza(api.ModelError, lambda: ajuste(m, tabla().transform(Domain(tabla().domain.attributes))),
          "sin objetivo", "no target")
    r = tabla(clases=0)
    with r.unlocked():
        r.Y[:] = r.Y * 1e30
    check(np.isfinite(ajuste(m, r).order.arrays["y"]).all(), "objetivo enorme")
    muchas = tabla(600, 14)
    nuevo = Design.new("table", task="classification")
    lanza(api.ModelError, lambda: ajuste(m, muchas, diseno=nuevo), "más clases de las que admite", "10")
    lanza(api.ModelError, lambda: ajuste(m, r, diseno=nuevo), "diseño de otra tarea", "another task")
    f = ajuste(m, tabla(), diseno=nuevo)
    check(not f.order.arrays and f.order.record is None and any("invented" in str(n) for n in f.notes),
          "desde cero: los datos no entrenan, y se dice")
    f = fitting.Fitting.make(nuevo, None, fitting.Setup(recipe=POCO))
    check(f.held_out() is None and f.counts() == (0, 0, 0), "o sin datos")
    lanza(api.ModelError, lambda: ajuste(m, None), "un ajuste sin datos", "Connect")
    pred = tabla(clases=0)
    pred = Table.from_numpy(Domain(pred.domain.attributes, ContinuousVariable("TabPFN 3")), pred.X, pred.Y)
    lanza(api.ModelError, lambda: ajuste(m, pred), "destilar TabPFN", "licence")


def _todas(ev, main, a, b, group, veces):
    """El remuestreo escrito sin prisa: todas las medidas, con scikit-learn, en cada vuelta."""
    plan, g = ev.plan, np.random.RandomState([0, 11])
    (_, filas), = plan.cuts
    y, n = plan.y[filas], len(filas)

    def mide(quien, s):
        c = ev.cells[quien, 0]
        return (scores.classification(y[s], c.value[s], c.proba[s]) if plan.classes else
                scores.regression(y[s], c.value[s])).get(main, np.nan)
    resta = lambda s: scores.better(main, mide(a, s), mide(b, s))
    if group is None:
        saca = lambda: g.randint(0, n, n)
    else:
        partes = [np.flatnonzero(group == k) for k in np.unique(group)]
        n = len(partes)
        saca = lambda: np.concatenate([partes[i] for i in g.randint(0, n, n)])
    d = resta(np.arange(len(y)))
    veces = np.array([resta(saca()) for _ in range(veces)])
    veces = veces[np.isfinite(veces)]
    bajo, alto = np.percentile(veces, [2.5, 97.5])
    return scores.Difference(d, bajo, alto, min(1., 2 * min((veces <= 0).mean(), (veces >= 0).mean())
                                                + 1 / len(veces)), n)


def _medida(n, clases, redondeo=None):
    """Una evaluación con dos modelos inventados, sin nada más que lo que usa el remuestreo."""
    g = np.random.default_rng(n + clases)
    y = g.integers(0, clases, n).astype(float) if clases else g.normal(size=n)
    celdas = {}
    for quien, ruido in (("a", 1.), ("b", 1.3)):
        if clases:
            p = np.exp(1.5 * np.eye(clases)[y.astype(int)] + ruido * g.normal(size=(n, clases)))
            p /= p.sum(axis=1, keepdims=True)
            p = p if redondeo is None else np.round(p, redondeo)
            celdas[quien, 0] = SimpleNamespace(value=p.argmax(axis=1).astype(float), proba=p)
        else:
            celdas[quien, 0] = SimpleNamespace(value=np.round(y + ruido * g.normal(size=n), 1),
                                               proba=None)
    plan = SimpleNamespace(kind=api.TABLE, classes=clases, y=y, cuts=[(None, np.arange(n))])
    return SimpleNamespace(plan=plan, cells=celdas)


def remuestreo():
    antes, fitting.RESAMPLES = fitting.RESAMPLES, 200
    try:
        for clases in (0, 2, 10):
            medidas = scores.MAIN["classification" if clases else "regression"]
            for n, redondeo, grupo in ((61, None, None), (48, 1, None), (90, 2, np.arange(90) // 6)):
                ev = _medida(n, clases, redondeo)
                for main in medidas:
                    nuevo = fitting.resampled(ev, main, "a", "b", grupo)
                    check(nuevo == _todas(ev, main, "a", "b", grupo, 200) and nuevo.p is not None,
                          "%s con %d clases y %d filas: diferencia, intervalo y p, idénticos" % (
                              main, clases, n))
    finally:
        fitting.RESAMPLES = antes
    ev, ya = _medida(48, 3), {}
    ev.cells["c", 0] = ev.cells["b", 0]
    uno = fitting.resampled(ev, "auc", "a", "b", drawn=ya)
    check(set(ya) == {"a", "b"} and fitting.resampled(ev, "auc", "a", "c", drawn=ya) == uno,
          "aprovechar lo ya calculado no cambia nada")
    lanza(Cancelled, lambda: fitting.resampled(ev, "auc", "a", "b", should_stop=lambda: True), "se para")
    t = time.monotonic()
    fitting.resampled(_medida(2000, 2), "auc", "a", "b")
    t = time.monotonic() - t
    check(t < 2, "2.000 filas y 2 clases, en menos de 2 s: %.2f" % t)


def resultado():
    m = usa("tabiclv2")
    d = tabla()
    f = ajuste(m, d)
    t = f.run()
    v = version(m, t)
    check(t.manifest["data"]["rows"] == f.counts()[0] and '"x0"' not in json.dumps(t.manifest)
          and '"c1"' not in json.dumps(t.manifest), "el manifiesto no lleva nombres")
    r = f.measure(t.manifest)
    o = r.outcome()
    nombres = [str(x.who.name) for x in o.rows]
    check(nombres[:2] == [v.name, "TabICLv2"] and len(nombres) >= 4 and all(
        x.metrics for x in o.rows) and all(x.fair for x in o.rows),
        "junto al de antes y a las referencias, con las mismas filas: %s" % nombres)
    (aprende, prueba), = r.evaluation.plan.cuts
    apart = set(np.flatnonzero(f.parts == 2))
    check(set(r.evaluation.plan.rows[prueba]) == apart and not set(
        r.evaluation.plan.rows[aprende]) & apart, "las filas de medir son las apartadas")
    g = r.gain()
    check(g.low <= g.value <= g.high and 0 < g.p <= 1 and g.n == len(apart), "con su intervalo")
    check(r.gain("reference") is not None and f.measure(None).trained is None, "también sin versión nueva")

    con = ajuste(m, d, fitting.Setup(group="quien", recipe=POCO))
    r = con.measure(con.run().manifest)
    check(r.gain().n == len(set(d.metas[con.parts == 2, 0])), "con grupos, cuentan los grupos")

    # la versión, en todo lo demás
    apartado = f.held_out()
    mod = FoundationLearner(v)(d[f.parts != 2])
    check(mod(apartado, 1).shape == (len(apartado), 3), "predice lo que no ha visto")
    path = os.path.join(carpeta(), "a.fundmodel")
    m.export_version(v.version, path, include_base=False)
    otro = usa("tabiclv2")
    otro.guarda(otro.ficha("tabiclv2"))
    nueva = otro.import_version(path)
    nueva = nueva["id"] if isinstance(nueva, dict) else nueva
    check(otro.store.get(nueva)["training"]["history"] == t.manifest["training"]["history"],
          "la curva viaja con la versión")


class SinAzar:
    """``os`` para ``seen``, con las sales siempre iguales: con unas al azar, unas filas nuevas dan
    «no se sabe» una de cada 600 veces, y la prueba fallaría sin que nada esté mal."""

    def __init__(self):
        self.urandom = np.random.default_rng(0).bytes

    def __getattr__(self, name):
        return getattr(os, name)


def vistas():
    seen.os = SinAzar()
    try:
        _vistas()
    finally:
        seen.os = os


def proporciones():
    """Con sales al azar: lo visto se nota siempre, y casi nunca se acusa a unas filas nuevas."""
    g, root = np.random.default_rng(3), carpeta()
    hoja = lambda n: [("x%d" % i, g.normal(size=n)) for i in range(4)] + [
        ("k", g.integers(0, 3, n).astype(float))]
    nuevas, vistas_ = [], []
    for _ in range(400):
        t = hoja(200)
        mapa, i = seen.Record.of_table(root, t).public, g.permutation(200)[:60]
        nuevas.append(seen.Rows("table", hoja(60)).against_public(mapa).verdict)
        vistas_.append(seen.Rows("table", [(a, v[i]) for a, v in t]).against_public(mapa).verdict)
    # medido con 27.000: el 0,15 % «no se sabe» y el 0,02 % «sí»; más de 8 de 400 no es casualidad
    check(set(vistas_) == {"yes"}, "solo con el mapa de bits, lo visto se nota siempre")
    check(len(nuevas) - nuevas.count("no") <= 8 and nuevas.count("yes") <= 3,
          "y unas filas nuevas casi nunca se confunden")


def _vistas():
    m = usa("tabiclv2", "chronos-2-small", "dinov2-small")
    d = tabla(400)
    f = ajuste(m, d)
    t = f.run()
    v = version(m, t)
    usado, libre = d[f.parts != 2], f.held_out()
    mira = lambda x: known.of_table(v, x.domain.attributes, x.X).verdict

    def todo(donde):
        g = np.random.default_rng(1)
        check(mira(usado) == "yes" and mira(libre) == "no", donde + ": lo usado y lo apartado")
        check(mira(usado[g.permutation(len(usado))[:60]]) == "yes", donde + ": un trozo desordenado")
        mas = Table.from_numpy(Domain((ContinuousVariable("nueva"),) + d.domain.attributes[::-1]),
                               np.column_stack([g.normal(size=len(usado)), usado.X[:, ::-1]]))
        check(mira(mas) == "yes", donde + ": más columnas y en otro orden")
        cambiada = Table.from_numpy(Domain([ContinuousVariable("z%d" % i) for i in range(4)] + [
            DiscreteVariable("otra", ("a", "b", "c"))]), usado.X)
        check(mira(cambiada) == "yes", donde + ": con otros nombres")
        vuelta = Table.from_numpy(Domain(d.domain.attributes[:4] + (DiscreteVariable(
            "k", ("c", "b", "a")),)), np.column_stack([usado.X[:, :4], 2 - usado.X[:, 4]]))
        check(mira(vuelta) == "yes", donde + ": categorías en otro orden")
        otros = tabla(300, semilla=5)
        check(mira(otros) == "no", donde + ": otros datos")
        mezcla = Table.concatenate([libre, usado[:40]])
        # con el mapa de bits, de unas decenas de filas entre muchas no se está seguro
        check(mira(mezcla) in (("yes",) if donde == "aquí" else ("yes", "unknown")),
              donde + ": mezclada con otras")
        check(known.of_table(v, d.domain.attributes[:2], usado.X[:, :2]).verdict != "yes"
              and mira(d[:0]) == "no", donde + ": con pocas columnas no se inventa nada")
    todo("aquí")

    # donde lo ve el usuario
    plan = lambda x: evaluate.Plan.make("table", x, evaluate.Setup(folds=3, repeats=1))
    e = evaluate.Evaluation(plan(d), [v, ref(m, "tabiclv2")])
    e.run()
    o = e.outcome()
    fila = o.row(v.version)
    check(fila.seen.verdict == "yes" and not fila.fair and o.leader.who.ref.key == "tabiclv2",
          "Evaluation: se nota, y no puede ser el mejor")
    lanza(api.ModelError, lambda: e.report(v.version), "no se guarda como evaluación", "learnt")
    justo = evaluate.Evaluation(plan(libre), [v])
    justo.run()
    m.store.add_metrics(v.version, justo.report(v.version))
    check(m.store.set_state(v.version, api.VALIDATED)["state"] == api.VALIDATED,
          "con lo apartado, sí, y ya se puede validar")
    r = trial.supervised(v, usado)
    check(r.beats_references() is None and r.seen is not None and any(
        "learnt" in str(w) for w in r.warnings), "la prueba rápida lo dice y no canta mejora")

    modelo = FoundationLearner(v)
    res = CrossValidation(k=3)(d, [modelo])
    check(res.failed[0] is not None and "learnt" in str(res.failed[0]),
          "Test & Score: falla con el motivo [%s]" % str(res.failed[0])[:60])
    res = TestOnTestData()(usado, libre, [modelo])
    check(res.failed[0] is None or res.failed[0] is False, "con lo apartado, funciona")
    hecho = modelo(usado)
    lanza(api.ModelError, lambda: hecho(usado[:20]), "lo mismo en Predictions", "learnt")
    check(len(hecho(usado[:20].transform(Domain(d.domain.attributes)))) == 20,
          "sin objetivo no hay nada que medir: predice")

    # una nieta hereda lo que vio su abuela
    f2 = ajuste(m, tabla(200, semilla=9), diseno=Design.tune(v))
    nieta = version(m, f2.run())
    check(known.of_table(nieta, d.domain.attributes, usado.X).verdict == "yes",
          "lo hereda la versión que sale de ella")

    # lo que viaja
    path = os.path.join(carpeta(), "a.fundmodel")
    m.export_version(nieta.version, path, include_base=False)
    with zipfile.ZipFile(path) as z:
        nombres, dentro = z.namelist(), b"".join(z.read(n) for n in z.namelist())
    clave = open(os.path.join(m.store.root, "seen", "key"), "rb").read()
    check(not any("seen" in n for n in nombres) and clave not in dentro
          and clave.hex().encode() not in dentro and b'"x0"' not in dentro
          and b"quien" not in dentro,
          "el zip no lleva ni las huellas, ni la clave, ni los nombres")
    mapa = m.store.get(v.version)["training"]["seen"][0]
    check(len(base64.b64decode(mapa["bits"])) * 8 < 1.6 * len(usado), "menos de dos bits por fila")
    otro = usa("tabiclv2")
    otro.guarda(otro.ficha("tabiclv2"))
    nueva = otro.import_version(path)
    vieja, v = v, ModelRef.of_manifest(otro.store.get(
        nueva["id"] if isinstance(nueva, dict) else nueva), otro.catalog)
    todo("en otro ordenador")
    una = [known.of_table(v, d.domain.attributes, usado.X[i:i + 1]).verdict for i in range(40)]
    check("yes" not in una, "allí, de una fila suelta no se puede asegurar nada")
    malos = ([], [None], [{"kind": "table"}], [{"kind": "table", "salt": 3}], {"a": 1}, "x",
             [dict(mapa, bits="%%%")], [dict(mapa, columns="abc")], [dict(mapa, chance="mucho")])
    man = otro.store.get(v.version)
    for x in malos:
        falso = dict(man, training=dict(man["training"], seen=x), base=None, parent=None)
        almacen = type("S", (), {"root": carpeta(), "get": lambda self, _, f=falso: f})()
        try:
            r = seen.check(almacen, "v", seen.Rows("table", known.columns(d.domain.attributes, usado.X)))
            check(r.verdict in ("no", "unknown"), "zip raro: %r" % (x if len(str(x)) < 40 else "…"))
        except Exception as e:  # pylint: disable=broad-except
            check(False, "zip raro: %r: %r" % (x, e))


def imagenes():
    m = usa("dinov2-small")
    d = images.read_folder(fotos(("a", "b"), 40))
    f = fitting.Fitting.make(Design.tune(ref(m, "dinov2-small")), d, fitting.Setup(recipe=POCO))
    check(sum(f.counts()) == 80 and len(f.order.params["paths"]) == f.counts()[0], str(f.counts()))
    t = f.run()
    v = version(m, t)
    check(not any(os.path.basename(p) in json.dumps(t.manifest) for p in f.order.params["paths"]),
          "el manifiesto no lleva nombres de fotos")
    r = f.measure(t.manifest)
    check(len(r.outcome().rows) >= 4 and all(x.fair for x in r.outcome().rows), "medido")
    lanza(api.ModelError, lambda: FoundationLearner(v)(f.held_out())(d[f.parts == 0]), "ya vistas",
          "learnt")
    check(len(FoundationLearner(v)(d[f.parts != 2])(f.held_out())) == f.counts()[2], "apartadas")
    rota = f.order.params["paths"][0]
    with open(rota, "wb") as g:
        g.write(b"no es una foto")
    f = fitting.Fitting.make(Design.tune(ref(m, "dinov2-small")), d, fitting.Setup(recipe=POCO))
    check(rota not in f.order.params["paths"] and any("cannot be used" in str(n) for n in f.notes),
          "una rota se deja fuera y se dice")
    lanza(api.ModelError, lambda: fitting.Fitting.make(
        Design.tune(ref(m, "dinov2-small")), tabla(), fitting.Setup()), "sin imágenes")


def temporales():
    m = usa("chronos-2-small")
    t, g = np.arange(200.), np.random.default_rng(0)
    y = np.column_stack([10 + 3 * np.sin(t / 3 + i) + g.normal(size=200) for i in range(3)] + [
        np.full(200, 4.)])
    d = Table.from_numpy(Domain([ContinuousVariable("s%d" % i) for i in range(4)]), y)
    s = fitting.Setup(horizon=10, targets=("s0", "s1", "s2", "s3"), recipe=POCO)
    dis = Design.tune(ref(m, "chronos-2-small"))
    f = fitting.Fitting.make(dis, d, s)
    check(f.ends == [(140, 160), (140, 160), (140, 160), (0, 0)] or f.ends[0][1] == 160,
          "lo último en el tiempo se aparta: %s" % (f.ends,))
    a = f.order.arrays
    check(len(a) == 3 and all(len(v) == 160 for v in a.values()) and np.array_equal(
        a["target/0"], y[:160, 0]) and any("do not change" in str(n) or "does not change" in str(n)
                                           for n in f.notes),
          "la constante se deja fuera, y lo apartado no llega al motor")
    got = f.run()
    v = version(m, got)
    r = f.measure(got.manifest)
    o = r.outcome()
    check(all(x.fair for x in o.rows) and min(e for c in r.evaluation.plan.cuts for _, e in c) >= 160,
          "se mide solo con lo apartado")
    many = series.read(d, [d.domain["s0"]])
    corta = series.Many([many.series[0].cut(80)], None) if hasattr(series, "Many") else None
    ya = forecaster.forecast(v, corta, 5).notes if corta else []
    check(any("learnt" in str(n) for n in ya) and not any(
        "learnt" in str(n) for n in forecaster.forecast(v, many, 5).notes),
        "pronosticar lo que ya vio, avisa; lo que sigue, no")
    lanza(api.ModelError, lambda: fitting.Fitting.make(dis, d[:35], s), "series cortas", "horizon of 10")
    infinita = d.copy()
    with infinita.unlocked():
        infinita.X[50, 0] = np.inf
    lanza(api.ModelError, lambda: fitting.Fitting.make(dis, infinita, s), "infinito en una serie",
          "infinite")
    lanza(api.ModelError, lambda: fitting.Fitting.make(dis, d, fitting.Setup(
        horizon=10, targets=("s3",))), "constante")
    lanza(api.ModelError, lambda: fitting.Fitting.make(dis, d, fitting.Setup(targets=("nada",))),
          "columna que no está")
    nuevo = fitting.Fitting.make(Design.new("series"), None, fitting.Setup(recipe=POCO))
    check(nuevo.order.params["series"] == 0, "desde cero sin datos")


if __name__ == "__main__":
    for prueba in (reparto, remuestreo, resultado, vistas, proporciones, imagenes, temporales):
        if len(sys.argv) == 1 or prueba.__name__ in sys.argv[1:]:
            print("-", prueba.__name__)
            prueba()
    runtime.use(None)
    fin()
