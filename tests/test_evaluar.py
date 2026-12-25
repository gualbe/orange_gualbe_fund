# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""El cálculo de una evaluación: cortes, fugas, medidas, fallos, parar, guardar y repetir."""
import json
import os
import sys
import warnings

import numpy as np

from _util import check, fin
from _modelos import fotos, ref, usa

from Orange.data import (ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table,
                         TimeVariable)

from orangecontrib.orange_gualbe_fund import api, evaluate as ev, images, references, runtime
from orangecontrib.orange_gualbe_fund import scores, series
from orangecontrib.orange_gualbe_fund.core import evaluations

warnings.simplefilter("ignore")
C = ContinuousVariable
RAPIDAS = (references.MAJORITY, references.MEAN, references.LOGISTIC, references.LINEAR)


def tabla(n=60, clases=2, d=3, semilla=0, extra=(), metas=(), m=None):
    r = np.random.default_rng(semilla)
    x = r.normal(size=(n, d))
    y = x[:, 0] + r.normal(0, .5, n)
    if clases:
        y = np.digitize(y, np.quantile(y, np.linspace(0, 1, clases + 1)[1:-1])).astype(float)
    objetivo = DiscreteVariable("y", [str(i) for i in range(clases)]) if clases else C("y")
    x = np.column_stack([x] + [e for _, e in extra])
    return Table.from_numpy(Domain([C("x%d" % i) for i in range(d)] + [v for v, _ in extra],
                                   objetivo, list(metas)), x, y, m)


def evalua(datos, refs, tipo="table", solo=RAPIDAS, corre=True, **kw):
    kw.setdefault("folds", 3)
    e = ev.Evaluation(ev.Plan.make(tipo, datos, ev.Setup(**kw)), refs, only=solo)
    if corre:
        e.run()
    return e


def error(f, *a, **kw):
    try:
        f(*a, **kw)
    except api.ModelError as e:
        return str(e)
    return ""


def cortes():
    y = np.repeat([0., 1., 2.], [50, 30, 10])
    c = ev.make_cuts(y, True, None, 5, 2, 0)
    check(len(c) == 10 and all(not set(a) & set(b) and len(a) + len(b) == 90 for a, b in c)
          and all(sorted(np.concatenate([b for _, b in c[i:i + 5]])) == list(range(90))
                  for i in (0, 5)), "cada fila se predice una vez por repetición, sin verla")
    check(all(list(np.bincount(y[b].astype(int))) == [10, 6, 2] for _, b in c),
          "con las clases en su proporción")
    check(not np.array_equal(c[0][1], c[5][1]) and all(
        np.array_equal(a[1], b[1]) for a, b in zip(c, ev.make_cuts(y, True, None, 5, 2, 0))),
          "cada repetición es distinta, y la misma semilla da lo mismo")
    # una huella fija: si cambia, dejan de repetirse las evaluaciones ya guardadas
    from orangecontrib.orange_gualbe_fund.core.files import fingerprint
    g = np.repeat(np.arange(18.), 5)
    todas = [fingerprint(*(np.asarray(p, dtype=np.int64) for x in ev.make_cuts(*k) for p in x))[:12]
             for k in ((y, True, None, 5, 2, 0), (y, False, None, 4, 1, 3), (y, True, g, 5, 2, 0))]
    check(todas == ESPERADAS, "los cortes son los de siempre %s" % todas)
    c = ev.make_cuts(y, True, g, 5, 2, 0)
    check(all(not set(g[a]) & set(g[b]) for a, b in c) and max(len(b) for _, b in c) <= 30,
          "por grupos, ninguno queda a los dos lados")
    p = ev.pick(y, True, 45)
    check(len(p) == 45 and list(np.bincount(y[p].astype(int))) == [25, 15, 5]
          and len(ev.pick(y, False, 7)) == 7 and len(ev.pick(y, True, None)) == 90, "la muestra")


ESPERADAS = ["8c8c5628ac3e", "6b7a9c199d40", "98ce733f8e68"]


def sin_fugas():
    m = usa("tabiclv2")
    r = ref(m, "tabiclv2")
    d = tabla(90)
    e = evalua(d, [r])
    # cambiar lo que se predice en un corte no cambia nada de lo que se contesta en él
    a, b = e.plan.cuts[0]
    otra = d.copy()
    with otra.unlocked():
        otra.Y[b] = 1 - otra.Y[b]
    plan2 = ev.Plan.make("table", otra, ev.Setup(folds=3))
    plan2.cuts = e.plan.cuts
    e2 = ev.Evaluation(plan2, [r], only=RAPIDAS)
    e2.run()
    check(all(np.array_equal(e.cells[c.key, 0].proba, e2.cells[c.key, 0].proba)
              for c in e.candidates), "el objetivo de lo que se predice no llega a nadie")
    # ni sus columnas cambian lo que se contesta en las demás filas (medias, escalas, categorías)
    otra = d.copy()
    with otra.unlocked():
        otra.X[b[0]] = 1e6
    plan3 = ev.Plan.make("table", otra, ev.Setup(folds=3))
    plan3.cuts = e.plan.cuts
    e3 = ev.Evaluation(plan3, [], only=None)
    completa = ev.Evaluation(e.plan, [], only=None)
    for x in (e3, completa):
        x.run()
    check(all(np.allclose(completa.cells[c.key, 0].proba[1:], e3.cells[c.key, 0].proba[1:])
              for c in e3.candidates), "la escala se aprende solo de las filas de aprender")
    # una columna que delata la partición: el grupo
    grupo = np.repeat(np.arange(15.), 6)
    g = DiscreteVariable("paciente", ["p%d" % i for i in range(15)])
    con = tabla(90, extra=[(g, grupo)])
    meta = Table.from_numpy(Domain(d.domain.attributes, d.domain.class_var, [g]), d.X, d.Y,
                            grupo[:, None].astype(object))
    e4, e5 = evalua(con, [r], group="paciente"), evalua(meta, [r], group="paciente")
    check(e4.outcome().rows[0].metrics == e5.outcome().rows[0].metrics
          and e4.plan.x.shape[1] == 3 and e4.plan.cuts_print == e5.plan.cuts_print
          and all(not set(grupo[p]) & set(grupo[q]) for p, q in e4.plan.cuts),
          "la columna del grupo no la ve nadie: el resultado es el mismo con ella que sin ella")
    # y una que dice en qué corte está cada fila no mejora a quien no la tiene
    parte = np.zeros(90)
    for k, (_, q) in enumerate(e.plan.cuts[:3]):
        parte[q] = k
    chiva = tabla(90, extra=[(C("parte"), parte)])
    e6 = evalua(chiva, [r], repeats=1)
    e7 = evalua(d, [r], repeats=1)
    # dentro de un corte vale lo mismo en todas las filas que se predicen, y las de aprender tienen
    # otro valor: no puede ordenar ni separar a ninguna
    dif = abs(e6.outcome().rows[0].metrics["auc"] - e7.outcome().rows[0].metrics["auc"])
    igual = [abs(x.metrics["auc"] - y.metrics["auc"]) for x, y in zip(
        e6.outcome().rows[1:], e7.outcome().rows[1:])]
    check(dif < .05 and max(igual) < .05, "una columna que delata el corte no da ventaja "
                                          "(%.3f, %.3f)" % (dif, max(igual)))


def medidas():
    """Contra scikit-learn, con y sin todas las clases en el corte."""
    from sklearn import metrics as sk
    r = np.random.default_rng(1)
    for n in (2, 4):
        p = r.dirichlet(np.ones(n), 80)
        y = r.integers(0, n, 80)
        v = p.argmax(axis=1)
        s = scores.classification(y, v, p)
        ids = list(range(n))
        uno = np.eye(n)[y]
        espera = {
            "accuracy": sk.accuracy_score(y, v), "mcc": sk.matthews_corrcoef(y, v),
            "f1": sk.f1_score(y, v, average="weighted"), "logloss": sk.log_loss(y, p, labels=ids),
            "brier": sk.brier_score_loss(y, p[:, 1]) if n == 2 else ((p - uno) ** 2).sum(1).mean() / 2,
            "auc": sk.roc_auc_score(y, p[:, 1]) if n == 2 else np.average(
                [sk.roc_auc_score(y == k, p[:, k]) for k in ids],
                weights=[(y == k).sum() * (y != k).sum() for k in ids])}
        check(all(abs(s[k] - v) < 1e-12 for k, v in espera.items()), "%d clases, como sklearn" % n)
        c, a, k = scores.reliability(y, p)
        check(k.sum() == 80 and abs(s["ece"] - np.nansum(abs(c - a) * k) / 80) < 1e-12, "fiabilidad")
    s = scores.classification([1, 1, 1], [1, 1, 0], np.array([[.2, .8], [.4, .6], [.7, .3]]))
    check("auc" not in s and "mcc" not in s and abs(s["accuracy"] - 2 / 3) < 1e-12,
          "con una sola clase, el AUC falta: no es 0")
    y, v = r.normal(size=50), r.normal(size=50)
    q = np.sort(r.normal(size=(50, 9)), axis=1)
    s = scores.regression(y, v, q)
    check(abs(s["rmse"] - sk.mean_squared_error(y, v) ** .5) < 1e-12
          and abs(s["mae"] - sk.mean_absolute_error(y, v)) < 1e-12
          and abs(s["r2"] - sk.r2_score(y, v)) < 1e-12 and abs(s["pinball"] - np.mean(
              [sk.mean_pinball_loss(y, q[:, i], alpha=a) for i, a in enumerate(scores.LEVELS)])) < 1e-12
          and abs(s["coverage"] - ((y >= q[:, 0]) & (y <= q[:, 8])).mean()) < 1e-12,
          "regresión, como sklearn")
    check("r2" not in scores.regression([1, 1], [1, 2]), "R² de un objetivo constante: falta")
    f = scores.forecast([1, np.nan, 3], [1, 5, 5], 2.)
    check(f["mae"] == 1 and f["mase"] == .5 and abs(f["smape"] - .25) < 1e-12
          and "mase" not in scores.forecast([1], [2], 0) and scores.forecast([np.nan], [1], 1) == {},
          "series, con huecos y sin escala")


def seguridad():
    from scipy import stats
    r = np.random.default_rng(0)
    d = r.normal(.1, .1, 10)
    s = scores.of_cuts(d, [80] * 10, [20] * 10)
    t = d.mean() / np.sqrt(d.var(ddof=1) * (1 / 10 + 20 / 80))
    check(abs(s.p - 2 * stats.t.sf(abs(t), 9)) < 1e-12 and s.low < s.value < s.high,
          "Nadeau y Bengio, con su fórmula")
    # con modelos iguales no debe «ganar» más del 5 % de las veces; la prueba t normal, sí
    malas = simples = 0
    for _ in range(300):
        x = r.normal(size=(100, 1))
        y = r.normal(size=100)
        dif = []
        for a, b in ev.make_cuts(y, False, None, 5, 2, int(r.integers(1e6))):
            k = len(a) // 2
            dif.append(np.mean((y[b] - y[a[:k]].mean()) ** 2) - np.mean((y[b] - y[a[k:]].mean()) ** 2))
        malas += scores.of_cuts(dif, [80] * 10, [20] * 10).p < .05
        simples += stats.ttest_1samp(dif, 0).pvalue < .05
    check(malas <= 21 and simples > malas, "sin diferencia de verdad, falsas alarmas: %d de 300 (y %d "
                                           "con la prueba t normal)" % (malas, simples))
    check(scores.of_cuts([.1] * 3 + [.2], [8] * 4, [2] * 4).why == "few"
          and scores.of_cuts([.1] * 6, [8] * 6, [2] * 6).why == "equal"
          and scores.of_series([1, 2, 3]).p is None and scores.of_series(np.arange(8.)).p < .05,
          "con pocos cortes o series no se da un valor p")
    p = scores.holm([.01, None, .04, .03])
    check(p[1] is None and np.allclose([p[0], p[2], p[3]], [.03, .06, .06]), "Holm")


def tareas():
    m = usa("tabiclv2", "tabiclv2-1") if any(
        e.key == "tabiclv2-1" for e in usa().catalog) else usa("tabiclv2")
    r = ref(m, "tabiclv2")
    for n in (2, 3, 0):
        e = evalua(tabla(80, n), [r], solo=None, folds=5, repeats=1)
        o = e.outcome()
        check(o.done == 5 and [x.who.name for x in o.rows][:1] == ["TabICLv2"] and len(o.rows) == 4
              and all(x.failure is None and set(x.metrics) <= set(scores.OF_TASK[o.task])
                      and scores.MAIN[o.task][0] in x.metrics for x in o.rows),
              "%s con todas sus referencias" % (o.task + str(n)))
        res = e.results()
        check(res.learner_names[0] == "TabICLv2" and res.predicted.shape == (4, 80)
              and (res.probabilities is None) == (not n) and len(res.folds) == 5
              and np.array_equal(res.actual, tabla(80, n).Y[res.row_indices]), "Evaluation Results")
        from Orange.evaluation import CA, MAE
        if n:
            check(np.allclose(CA(res), [x.metrics["accuracy"] for x in o.rows]), "misma exactitud "
                  "que Orange")
        else:
            check(np.allclose(MAE(res), [x.metrics["mae"] for x in o.rows]), "mismo MAE que Orange")
    # cambiar de medida no calcula nada
    antes = len(m.client.pedidos)
    e = evalua(tabla(80), [r])
    antes = len(m.client.pedidos)
    check(e.outcome("logloss").main == "logloss" and e.outcome("mcc").best and
          len(m.client.pedidos) == antes, "cambiar de medida no recalcula")
    # categóricas, huecos y categorías que no se han visto
    d = DiscreteVariable("c", ["a", "b", "z"])
    c = np.r_[np.arange(79) % 2, 2.]
    c[5] = np.nan
    e = evalua(tabla(80, extra=[(d, c), (C("vacía"), np.full(80, np.nan))]), [r], solo=None)
    check(e.plan.categorical == [3] and not e.failures, "categorías nuevas, huecos y columnas vacías")
    # sin CatBoost ni statsmodels
    antes = references.has_catboost, references.has_statsmodels
    references.has_catboost = references.has_statsmodels = lambda: False
    try:
        e = evalua(tabla(80, extra=[(d, c)]), [r], solo=None)
        check(e.references[-1].name == references.TREES and not e.failures,
              "sin CatBoost, los árboles de scikit-learn, con su nombre")
        check(references.forecasting(True)[-1] == references.SIMPLE_SMOOTHING, "sin statsmodels")
    finally:
        references.has_catboost, references.has_statsmodels = antes


def raros():
    m = usa("tabiclv2")
    r = ref(m, "tabiclv2")
    d = tabla(40)
    with d.unlocked():
        d.Y[[1, 7]] = np.nan
    e = evalua(d, [r])
    check(len(e.plan.y) == 38 and "2 rows without a target" in str(e.plan.notes[0])
          and 1 not in e.results().row_indices, "filas sin objetivo: fuera, y se dice")
    plana = tabla(40)
    with plana.unlocked():
        plana.Y[:] = 1
    check("same class" in error(evalua, plana, [r]), "una sola clase")
    plana = tabla(40, 0)
    with plana.unlocked():
        plana.Y[:] = 3
    check("the same in all the rows" in error(evalua, plana, [r]), "objetivo constante")
    check("at least 10 rows" in error(evalua, tabla(8), [r]), "muy pocas filas")
    check("no target" in error(evalua, Table.from_numpy(Domain([C("a")]), np.ones((20, 1))), [r]),
          "sin objetivo")
    sola = Table.from_numpy(Domain([DiscreteVariable("g", list("abcd"))], C("y")),
                            np.arange(20.)[:, None] % 4, np.arange(20.))
    check("no features" in error(evalua, sola, [r], group="g"), "solo está la columna del grupo")
    check("same group" in error(evalua, Table.from_numpy(Domain([C("a"), DiscreteVariable(
        "g", ["u"])], C("y")), np.c_[np.arange(20.), np.zeros(20)], np.arange(20.)), [r], group="g"),
          "un solo grupo")
    # una clase con una sola fila: en su corte nadie la ha visto
    rara = tabla(40, 3)
    with rara.unlocked():
        rara.Y[:] = np.r_[np.arange(39) % 2, 2]
    e = evalua(rara, [r], solo=None)
    check(any("classes to predict that are not among" in str(n) for n in e.plan.notes)
          and not e.failures and e.outcome().done == 6, "clase ausente al aprender: se dice")
    # grupos con una sola clase cada uno
    g = DiscreteVariable("g", ["u", "v"])
    dos = tabla(40, extra=[(g, np.zeros(40))])
    with dos.unlocked():
        dos.X[:, 3] = dos.Y
    check("every cut" in error(evalua, dos, [r], group="g"), "si en todos los cortes falta una clase")
    # fallos
    igual = ref(m, "chronos-3-mini")
    falta = ref(m, "tabpfn-3") if any(e.key == "tabpfn-3" for e in m.catalog) else ref(
        m, next(e.key for e in m.catalog if e.data == "table" and e.key != "tabiclv2" and e.adapter))
    e = evalua(tabla(60), [r, igual, falta])
    o = e.outcome()
    check(o.done == 6 and not o.row(igual.version).metrics and "not for this kind" in str(
        o.row(igual.version).failure) and "not on this computer" in str(o.row(falta.version).failure)
          and o.rows[0].metrics and len(e.results().learner_names) == 3,
          "lo que falla sale aparte, con su causa y sin medidas, y no tumba a los demás")
    llamadas = [0]
    pide = m.client._contesta

    def a_veces(op, params, a):
        if op == "predict":
            llamadas[0] += 1
            if llamadas[0] == 3:
                raise api.WorkerDied("The engine stopped")
        return pide(op, params, a)
    m.client._contesta = a_veces
    e = evalua(tabla(60), [r])
    o = e.outcome()
    check(e.failures and not o.rows[0].metrics and o.done == 6 and o.best and not o.comparisons,
          "si falla en un corte no se le hace la media de los otros")
    check(error(e.report, r.version) != "", "ni se puede guardar")
    e.retry()
    e.run()
    check(not e.failures and llamadas[0] == 7 and e.outcome().rows[0].metrics,
          "volver a intentarlo calcula solo lo que faltaba")
    m.client._contesta = pide


def parar():
    m = usa("tabiclv2")
    r = ref(m, "tabiclv2")
    entera = evalua(tabla(60), [r])
    e = evalua(tabla(60), [r], corre=False)
    vistos = []

    def corte():
        vistos.append(e.outcome())
    try:
        e.run(should_stop=lambda: len(vistos) >= 2, on_cut=corte)
        check(False, "tenía que parar")
    except api.Cancelled:
        pass
    pedidas = sum(op == "predict" for op, *_ in m.client.pedidos)
    check(len(vistos) == 2 and vistos[-1].done == 2 and vistos[-1].rows[0].metrics
          and vistos[-1].comparisons[0].difference.why == "few" and not e.complete,
          "al parar se conserva lo hecho, y con dos cortes no se concluye")
    check(error(e.report, r.version) != "", "a medias no se puede guardar")
    pasos = []
    e.run(progress=lambda *a: pasos.append(a))
    despues = sum(op == "predict" for op, *_ in m.client.pedidos)
    check(e.complete and despues - pedidas == 4 and all(
        e.outcome().rows[i].metrics == entera.outcome().rows[i].metrics for i in range(3)),
          "seguir no repite nada y da lo mismo que de una vez")
    check(pasos[0][2] == 12 and 0 <= pasos[0][1] <= pasos[-1][1] <= 12 and e.remaining() == 0,
          "el progreso cuenta lo que falta")
    # añadir otro modelo
    base = m.store.versions()[0]
    from _modelos import propia
    v = propia(m, "Mío", 1, base["id"])
    mio = api.ModelRef.of_manifest(v, m.catalog)
    e.use([r, mio])
    check(len(e.pending) == 6 and len(e.finished) == 0, "un modelo más: solo falta él")
    e.run()
    o = e.outcome()
    check(len(o.comparisons) == 3 and o.done == 6 and o.leader is not None
          and all(c.difference.why == "equal" for c in o.comparisons[2:]), "dos modelos, comparados "
          "también entre sí")
    viejo, e = e, e.fork([mio])
    check(len(viejo.models) == 2 and (r.version, 0) in viejo.cells, "sin tocar la de antes")
    check(e.complete and all(k[0] != r.version for k in e.cells), "y quitarlo quita lo suyo")


def con_imagenes():
    m = usa("dinov2-small")
    r = ref(m, "dinov2-small")
    carpeta = fotos(n=9)
    d = images.read_folder(carpeta)
    with open(d_ruta(d, 3), "wb") as f:
        f.write(b"rota")
    e = evalua(d, [r], "image", solo=None)
    o = e.outcome()
    check(o.size == 17 and any("1 image cannot be used" in str(n) for n in e.plan.notes)
          and o.rows[0].metrics["auc"] > .9 and o.rows[0].learn is not None and not e.failures,
          "imágenes, sin la rota para nadie")
    rep = e.report(r.version)
    check("foto" not in json.dumps(rep) and rep["partitions"]["image"] == 2, "sin rutas")
    # la misma carpeta en otro sitio: es la misma evaluación
    import shutil
    from _util import carpeta as nueva
    otra = os.path.join(nueva(), "copiada")
    shutil.copytree(carpeta, otra)
    x = ev.repeat(evaluations.read_one(rep), r, images.read_folder(otra))
    check(x.verdict == ev.SAME, "se repite con la carpeta en otro sitio")
    os.remove(d_ruta(images.read_folder(otra), 0))
    check(ev.repeat(evaluations.read_one(rep), r, images.read_folder(otra)).verdict
          == ev.OTHER_DATA, "y con una foto menos se nota")


def d_ruta(d, i):
    return images.paths(d, images.find_variable(d))[i]


def ondas(n=80, k=3, tiempo=False):
    r = np.random.default_rng(0)
    t = np.arange(n)
    x = np.array([50 + 10 * np.sin(2 * np.pi * (t + 3 * i) / 12) + r.normal(0, 1, n)
                  for i in range(k)]).T
    v = [C("serie %d ñ" % i) for i in range(k)]
    if tiempo:
        return Table.from_numpy(Domain([TimeVariable("fecha")] + v), np.c_[t * 86400., x])
    return Table.from_numpy(Domain(v), x)


def con_series():
    m = usa("chronos-3-mini")
    r = ref(m, "chronos-3-mini")
    d = ondas(k=9)
    todas = tuple(v.name for v in d.domain.attributes)
    e = evalua(d, [r], "series", solo=None, targets=todas, horizon=6)
    o = e.outcome()
    check(o.done == 3 and o.size == 9 and len(o.rows) == 4 and o.best in (
              references.CYCLE, references.SMOOTHING, references.SIMPLE_SMOOTHING)
          and o.comparisons[0].difference.p < .05 and o.comparisons[0].difference.value < 0
          and len(e.by_step(r.version)) == 6 and e.results() is None and e.reliability(r.version)
          is None, "series: tres orígenes, error por paso, y pierde con claridad")
    check([c[0][1] for c in e.plan.cuts] == [62, 68, 74] and all(
        len(p.values) == end for k, c in enumerate(e.plan.cuts)
        for (_, end), p in zip(c, e.plan.pasts(k))), "cada origen ve solo lo anterior")
    # cambiar lo que viene después del origen no cambia el pronóstico
    otra = d.copy()
    with otra.unlocked():
        otra.X[74:] = 1000
    e2 = evalua(otra, [r], "series", solo=None, targets=todas, horizon=6)
    check(all(np.array_equal(e.cells[c.key, k].value, e2.cells[c.key, k].value)
              for c in e.candidates for k in range(3)), "sin mirar el futuro")
    una = evalua(d, [r], "series", targets=todas[:1], horizon=6, solo=None).outcome()
    check(una.comparisons[0].difference.why == "few" and una.comparisons[0].difference.p is None,
          "una sola serie: sin valor p")
    x = d.X.copy()
    x[:, 1], x[:-14, 2] = 5, np.nan
    x[40, 0] = np.nan
    e = evalua(Table.from_numpy(d.domain, x), [r], "series", targets=todas, horizon=6, solo=None)
    notas = " ".join(map(str, e.plan.notes))
    check(e.plan.size == 8 and "1 series does not change" in notas and "serie 1 ñ" in notas and not e.failures,
          "una serie constante, fuera; una corta, con los orígenes que le caben")
    check("up to 74" in error(evalua, d, [r], "series", targets=todas, horizon=79),
          "horizonte más largo que las series: se dice hasta cuánto se puede")
    check("do not change" in error(evalua, Table.from_numpy(d.domain, np.ones_like(x)), [r], "series",
                                   targets=todas, horizon=6), "todas constantes")
    corta = evalua(d, [r], "series", targets=todas, horizon=20, origins=5, solo=None)
    check(len(corta.plan.cuts) == 3 and "3 of the 5 origins" in str(corta.plan.notes[-1]),
          "no caben todos los orígenes")
    # por grupos, con tiempo, desordenada
    g = StringVariable("tienda")
    largo = Table.from_numpy(Domain([TimeVariable("t"), C("v")], None, [g]),
                             np.c_[np.tile(np.arange(60) * 86400., 2), np.r_[d.X[:60, 0], d.X[:60, 1]]],
                             None, np.repeat(["A", "B"], 60)[:, None].astype(object))
    e = evalua(largo[::-1], [r], "series", targets=("v",), time="t", by="tienda", horizon=5, solo=None)
    rep = e.report(r.version)
    check(e.plan.size == 2 and rep["partitions"]["by"] == 2 and rep["partitions"]["time"] == 0
          and rep["partitions"]["targets"] == [1] and "tienda" not in json.dumps(rep),
          "series por grupos y con fecha; en lo guardado, solo posiciones")
    check(ev.repeat(evaluations.read_one(rep), r, largo).verdict == ev.SAME,
          "y se repite aunque la tabla venga en otro orden")


def suavizado():
    """La referencia de series prueba el ciclo del calendario aunque sea débil, y no lo ve en el ruido."""
    if not references.has_statsmodels():
        return print("  (sin statsmodels)")
    dia, mes = series.Step("seconds", 86400.), series.Step("months", 1)
    hora, minuto = series.Step("seconds", 3600.), series.Step("seconds", 60.)
    una = lambda y, paso: series.One("", "", "", np.arange(len(y)) * 1., y, paso)
    f = lambda y, paso, h: references.forecast(references.SMOOTHING, [una(y, paso)], h)
    r = np.random.default_rng(3)
    t = np.arange(379)
    semana = np.array([-1, -.5, 0, .2, .4, .8, .1])
    y = 20 + .7 * semana[t % 7] + .5 * r.normal(size=379)
    check(series.period(una(y[:365], dia)) == 1, "el ciclo es débil: a simple vista no se ve")
    con = f(y[:365], dia, 14).value[0]
    sin = f(y[:365], series.Step("rows", 1), 14).value[0]
    real = 20 + .7 * semana[t[365:] % 7]
    check(np.allclose(con[:7], con[7:], atol=.05) and np.ptp(con) > .5 and
          np.abs(con - real).mean() < .5 * np.abs(sin - real).mean(),
          "pero el suavizado lo aprovecha")
    planas = [np.ptp(np.diff(f(10 + r.normal(size=60), mes, 12).value[0])) < .2 for _ in range(12)]
    check(sum(planas) >= 11, "60 meses de puro ruido: no se inventa un año")
    corta = f(r.normal(size=16), dia, 3)
    check(np.isfinite(corta.value).all() and np.isfinite(corta.quantiles).all(), "dos semanas justas")
    # los pasos con dos ciclos: gana el que hay, y sin tardar
    for paso, ciclos, n in ((hora, (24, 168), 1500), (minuto, (60, 1440), 5000)):
        check(paso.periods == ciclos, "ciclos de %s" % (ciclos,))
        for c in ciclos:
            y = 10 + 3 * np.sin(2 * np.pi * np.arange(n + 60) / c) + .3 * r.normal(size=n + 60)
            g = f(y[:n], paso, 60)
            check(np.abs(g.value[0] - y[n:]).mean() < .8 and g.predict < 8,
                  "ciclo de %d pasos: error %.2f en %.1f s" % (
                      c, np.abs(g.value[0] - y[n:]).mean(), g.predict))
    # el tiempo previsto cuenta con ellos
    d = ondas(tiempo=True)
    check(series.longest_cycle(d, d.domain["fecha"]) == 7 and series.longest_cycle(d, None) == 1,
          "ciclo más largo que cabe esperar")
    m = usa("chronos-3-mini")
    p = lambda n, c: ev.estimate("series", ev.Setup(), [ref(m, "chronos-3-mini")], 100, length=n,
                                 cycle=c)
    check(p(5000, 1440) > 5 * p(5000, 7) and p(2000, 1440) < 1.1 * p(2000, 7),
          "tiempo previsto: más con un ciclo largo, si cabe en la serie")


def contraste():
    """Lo mismo que Test & Score y que Orange3-Timeseries, con sus propias funciones."""
    from Orange.classification import LogisticRegressionLearner
    from Orange.evaluation import (AUC, CA, F1, MAE, R2, RMSE, LogLoss,
                                   MatthewsCorrCoefficient, TestOnTestData)
    from orangecontrib.orange_gualbe_fund.learner import FoundationLearner
    m = usa("tabiclv2", "chronos-3-mini")
    r = ref(m, "tabiclv2")
    for n in (2, 4, 0):
        d = tabla(90, n)
        e = evalua(d, [r], solo=None, folds=5, repeats=1)
        o, res = e.outcome(), e.results()
        suyas = {"auc": AUC, "accuracy": CA, "f1": lambda x: F1(x, average="weighted"), "logloss": LogLoss,
                 "mcc": MatthewsCorrCoefficient} if n else {"rmse": RMSE, "mae": MAE, "r2": R2}
        dif = {}
        for k, f in suyas.items():
            # Orange junta las filas de todos los cortes salvo en el AUC: aquí, corte a corte
            en = np.array([np.asarray(f(res.get_fold(i)) if k != "auc" else f(
                _suelto(res.get_fold(i)))) for i in range(5)])
            dif[k] = np.abs(en.mean(axis=0) - [x.metrics[k] for x in o.rows]).max()
        check(max(dif.values()) < 1e-9, "las medidas, como las de Orange: %d clases %s" % (
            n, {k: "%.0e" % v for k, v in dif.items()}))
        if n:
            junto = abs(np.asarray(AUC(res)) - [x.metrics["auc"] for x in o.rows]).max()
            check(junto < 1e-9, "el AUC es el que enseña Test & Score (%.0e)" % junto)
        a, b = e.plan.cuts[2]
        test = TestOnTestData()(d[a], d[b], [FoundationLearner(r)] + (
            [LogisticRegressionLearner()] if n else []))
        mio = e.cells[r.version, 2]
        check(np.allclose(test.probabilities[0], mio.proba) if n else
              np.allclose(test.predicted[0], mio.value), "y el modelo contesta lo mismo que dentro de "
              "Test & Score")
    # Timeseries
    try:
        from orangecontrib.timeseries import Timeseries
        from orangecontrib.timeseries.functions import model_evaluation
    except Exception:  # pylint: disable=broad-except
        print("- Orange3-Timeseries no está: no se contrasta")
        return
    from orangecontrib.orange_gualbe_fund.forecaster import SeriesModel
    c = ref(m, "chronos-3-mini")
    d = ondas(k=1, tiempo=True)
    v = d.domain.attributes[1]
    ts = Timeseries.from_data_table(d.transform(Domain([d.domain[0]], v)))
    suya = model_evaluation(ts, [SeriesModel(c)], 3, 6)
    e = evalua(d, [c], "series", targets=(v.name,), time="fecha", horizon=6, solo=None)
    mal = [e._real(0, x[0][1]) - e.cells[c.version, k].value[0] for k, x in enumerate(e.plan.cuts)]
    # lo que Timeseries llama MAE es la mediana del error, no la media
    check(abs(suya[1][2] - np.median(np.abs(mal))) < 1e-9
          and abs(suya[1][1] - np.sqrt(np.mean(np.square(mal)))) < 1e-9
          and abs(np.mean(np.abs(mal)) - e.outcome().rows[0].metrics["mae"]) < 1e-9,
          "mismos errores que Orange3-Timeseries, con los mismos orígenes")


def _suelto(res):
    res.score_by_folds = False
    return res


def guardar():
    m = usa("tabiclv2")
    r = ref(m, "tabiclv2")
    for n in (3, 0):
        d = tabla(60, n, metas=[StringVariable("nombre secreto")],
                  m=np.array([["Ana"]] * 60, dtype=object))
        e = evalua(d, [r], solo=None, rows=50)
        rep = e.report(r.version)
        texto = json.dumps(rep)
        check(not any(t in texto for t in ("x0", "nombre", "Ana", "/", "\"y\"")),
              "ni datos, ni nombres de columnas, ni rutas")
        m.store.add_metrics(r.version, rep)
        leida = evaluations.latest(m.store.get(r.version))
        check(leida.repeatable and leida.metrics == rep["metrics"], "se guarda y se lee igual")
        x = ev.repeat(leida, r, d)
        check(x.verdict == ev.SAME and all(f[1] == f[2] for f in x.rows + x.reference)
              and len(x.rows) == len(rep["metrics"]) and not x.changed, "se repite, con lo mismo")
        otra = d.copy()
        with otra.unlocked():
            otra.X[0, 0] += 1e-9
        check(ev.repeat(leida, r, otra).verdict == ev.OTHER_DATA
              and ev.repeat(leida, r, d[:-1]).verdict == ev.OTHER_DATA
              and ev.repeat(leida, r, tabla(60, 2)).verdict == ev.OTHER_DATA
              and ev.repeat(leida, r, Table.from_numpy(Domain([C("a")]), np.ones((20, 1)))).verdict
              == ev.OTHER_DATA, "con otros datos se nota por la huella")
    # el modelo ya no contesta lo mismo
    pide = m.client._contesta
    m.client._contesta = lambda op, p, a: (lambda s: (s[0], {k: v * 1.01 for k, v in s[1].items()}))(
        pide(op, p, a))
    x = ev.repeat(leida, r, d)
    check(x.verdict == ev.DIFFERENT and not all(f[3] for f in x.rows)
          and all(f[3] for f in x.reference), "si el modelo contesta otra cosa, se ve")
    m.client._contesta = pide
    m.engine.versions = lambda: {"torch": "3.0"}
    check(("torch", "2.9.1", "3.0") in ev.repeat(leida, r, d).changed, "bibliotecas distintas: se dice")
    # lo que llega en un fichero puede ser cualquier cosa
    for cambio in ({"seed": "x"}, {"seed": -1}, {"partitions": dict(rep["partitions"], folds=0)},
                   {"partitions": dict(rep["partitions"], folds=10 ** 9)}, {"task": "otra"},
                   {"partitions": {"fingerprint": "b" * 64}}, {"data": {}}):
        check("does not say how" in error(ev.repeat, evaluations.read_one(dict(rep, **cambio)), r, d),
              "incompleta: %s" % str(cambio)[:40])
    check(ev.repeat(evaluations.read_one(dict(rep, partitions=dict(rep["partitions"], group=99))), r, d)
          .verdict == ev.OTHER_DATA, "una columna que no está")
    check(ev.repeat(evaluations.read_one(dict(rep, seed=5)), r, d).verdict == ev.OTHER_CUTS,
          "otra semilla: no son los mismos cortes")


def estimar():
    m = usa("tabiclv2")
    a, b = ref(m, "tabiclv2"), ref(m, "tabfm-1.1")
    s = ev.Setup()
    t = lambda *a, **k: ev.estimate(*a, **k)
    check(t("table", s, [a], 300, 10) < t("table", s, [a], 3000, 10) < t("table", s, [a, a], 30000, 50)
          and t("image", s, [a], 100) < t("image", s, [a, a], 1000)
          and t("series", s, [a], 10, length=100) < t("series", s, [a], 1000, length=1000)
          and t("table", s, [b], 300, 10) > 1.5 * t("table", s, [a], 300, 10)
          and t("image", s, [a, a], 43, classes=6) < 70            # medido: 38 s
          and t("table", ev.Setup(rows=100), [a], 10 ** 6, 10) == t("table", s, [a], 100, 10),
          "la estimación crece con los datos, y cuenta con la muestra")


if __name__ == "__main__":
    for prueba in (cortes, sin_fugas, medidas, seguridad, tareas, raros, parar, con_imagenes,
                   con_series, suavizado, contraste, guardar, estimar):
        if len(sys.argv) == 1 or prueba.__name__ in sys.argv[1:]:
            prueba()
    runtime.use(None)
    fin()
