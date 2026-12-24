# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""De una tabla a series: orden, huecos, grupos, pasos, covariables y la prueba con los datos."""
import numpy as np
from Orange.data import (ContinuousVariable, DiscreteVariable, Domain, Table, TimeVariable)

from _util import check, fin, lanza
from _modelos import ref, usa

from orangecontrib.orange_gualbe_fund import api, series, trial

DIA = 86400.


def fechas(texto, n, unidad):
    return (np.datetime64(texto, unidad) + np.arange(n) * np.timedelta64(1, unidad)).astype(
        "datetime64[s]").astype(np.int64).astype(float)


def tabla(t, y, grupo=None, **mas):
    """Tabla con tiempo, objetivo y covariables; ``grupo`` es una columna de clases."""
    columnas = [TimeVariable("t", have_date=1), ContinuousVariable("y")]
    datos = [t, y]
    if grupo is not None:
        nombres = sorted(set(grupo))
        columnas.append(DiscreteVariable("g", nombres))
        datos.append([nombres.index(v) for v in grupo])
    for k, v in mas.items():
        columnas.append(ContinuousVariable(k))
        datos.append(v)
    return Table.from_numpy(Domain(columnas), np.array(datos, dtype=float).T)


def lee(d, **kw):
    t = d.domain["t"] if "t" in d.domain else None
    return series.read(d, [d.domain["y"]], t, **kw)


def claves(notas):
    return " | ".join(n.key for n in notas)


def pasos():
    def fin_de(texto, n, unidad):
        t = fechas(texto, n, unidad)
        p = series.find_step(t)
        return p, p.after(t[-1], 2).astype("datetime64[s]").astype("datetime64[D]").astype(str)
    p, f = fin_de("2024-11-30", 5, "D")
    check(p.kind == "seconds" and list(f) == ["2024-12-05", "2024-12-06"], "diario")
    meses = np.array(["2024-01-31", "2024-02-29", "2024-03-31"], "datetime64[s]").astype(
        np.int64).astype(float)
    p = series.find_step(meses)
    check(p.kind == "months" and list(p.after(meses[-1], 2).astype("datetime64[s]").astype(
        "datetime64[D]").astype(str)) == ["2024-04-30", "2024-05-31"], "fin de mes")
    check(series.find_step(np.array([0, 1, 5.3, 6, 100.7])) is None, "irregular")


def leer():
    t, y = fechas("2024-01-01", 30, "D"), np.arange(30.)
    m = lee(tabla(t, y))
    check(len(m.series) == 1 and not m.notes and m.series[0].name == "y", "una serie limpia")
    orden = np.random.default_rng(0).permutation(30)
    m = lee(tabla(t[orden], y[orden]))
    check((m.series[0].values == y).all() and "sorted" in claves(m.notes), "desordenada")
    sin = np.delete(np.arange(30), [4, 5, 11])
    m = lee(tabla(t[sin], y[sin]))
    v = m.series[0].values
    check(len(v) == 30 and np.isnan(v[[4, 5, 11]]).all() and v[12] == 12 and
          m.notes[0].fmt == (3,), "con huecos: ocupan su sitio y se cuentan")
    y2 = y.copy()
    y2[[0, 7, 28, 29]] = np.nan
    s = lee(tabla(t, y2)).series[0]
    check(len(s.values) == 27 and np.isnan(s.values[6]) and s.times[-1] == t[27],
          "lo que falta al final es lo que se pronostica")
    m = lee(tabla(np.r_[t, t[3]], np.r_[y, 99.]))
    check(len(m.series[0].values) == 30 and m.series[0].values[3] == 99 and
          "repeat" in claves(m.notes), "instantes repetidos: el último")
    m = lee(tabla(np.r_[t[:-1], np.nan], y))
    check(len(m.series[0].values) == 29 and "without a time" in claves(m.notes), "sin tiempo")
    m = lee(tabla(np.cumsum(np.random.default_rng(1).exponential(1e4, 30)), y))
    check(len(m.series[0].values) == 30 and "evenly" in claves(m.notes), "irregular: avisa")
    grupo = ["a"] * 30 + ["b"] * 12 + ["c"] * 2
    d = tabla(np.r_[t, t[:12], t[:2]], np.r_[y, y[:12] * 2, 1, 2], grupo)
    m = lee(d, group=d.domain["g"])
    check([(s.name, len(s.values)) for s in m.series] == [("a", 30), ("b", 12)] and
          m.notes[0].fmt[0] == 1 and m.notes[0].fmt[2] == "c",
          "varias de distinta largura; la muy corta se deja fuera y se dice cuál")
    lanza(api.ModelError, lambda: lee(tabla(t[:2], y[:2])), "todas muy cortas", "too short")
    lanza(api.ModelError, lambda: series.read(d, []), "ninguna columna", "at least one column")
    sin_tiempo = Table.from_numpy(Domain([ContinuousVariable("y")]), y[:, None])
    s = lee(sin_tiempo).series[0]
    check(s.step.kind == "rows" and list(s.step.after(s.times[-1], 2)) == [31, 32],
          "sin columna de tiempo: por filas")
    s = lee(tabla(t, np.full(30, 7.))).series[0]
    check(series.period(s) == 1 and (series.repeat_last(s, 3) == 7).all(), "constante")
    s = lee(tabla(fechas("2024-01-01", 70, "D"), np.tile([1., 2, 3, 4, 5, 9, 9], 10))).series[0]
    check(series.period(s) == 7 and list(series.repeat_last(s, 8, 7)) ==
          [1, 2, 3, 4, 5, 9, 9, 1], "ciclo semanal")


def futuro():
    t = fechas("2024-01-01", 40, "D")
    d = tabla(t[:30], np.arange(30.), precio=np.arange(30.), promo=np.ones(30))
    dom = d.domain
    m = lee(d, covariates=[dom["precio"], dom["promo"]])

    def pide(tab, h=5):
        return series.future_covariates(m, h, tab, [dom["precio"], dom["promo"]], dom["t"], None)
    todo = tabla(t[30:], np.full(10, np.nan), precio=np.arange(30., 40), promo=np.zeros(10))
    f, notas = pide(todo[::-1])
    check(list(f[0]["precio"]) == [30, 31, 32, 33, 34] and not notas,
          "se casan por la fecha, no por el orden")
    f, notas = pide(todo[:3])
    check(f == [{}] and [n.fmt[1:] for n in notas] == [(2, 5)] * 2,
          "incompletas: solo cuenta su pasado, y se dice")
    f, notas = pide(todo, 12)
    check(f == [{}] and notas, "un horizonte más largo que lo que se sabe")
    with todo.unlocked():
        todo.X[1, 2] = np.nan
    f, notas = pide(todo)
    check(list(f[0]) == ["promo"] and len(notas) == 1, "un hueco en una no estropea la otra")
    f, notas = pide(Table("iris"))
    check(f == [{}] and "none of the chosen" in claves(notas), "otra tabla que no tiene que ver")
    pedido = series.request(m.series, [{"promo": np.zeros(5)}])[0]
    check(set(pedido.past) == {"precio", "promo"} and set(pedido.future) == {"promo"},
          "lo que se pide al motor")


def pruebas():
    m = usa("chronos-3-mini")
    t = fechas("2015-01", 120, "M")
    azar = np.random.default_rng(0)
    y = 10 + 5 * np.sin(np.arange(120) * np.pi / 6) + azar.normal(0, .1, 120)
    r = trial.run(ref(m, "chronos-3-mini"), tabla(t, y))
    check([s.reference for s in r.scores] == [False, True, True] and
          r.scores[2].values["mase"] < r.scores[1].values["mase"] and
          r.beats_references() is False, "junto a repetir el último valor y el último ciclo")
    check(len(m.client.pedidos[-1][2]["target/0"][0]) + r.how.fmt[0] == 120,
          "el modelo no ve el final escondido")
    lanza(api.ModelError, lambda: trial.run(ref(m, "chronos-3-mini"), tabla(t[:4], y[:4])),
          "demasiado corta", "too short")
    check("no numeric" in trial.admits(ref(m, "chronos-3-mini"), Table("zoo")[:, :0]).key,
          "sin columnas numéricas")
    check("not a series" in trial.admits(ref(m, "chronos-3-mini"), Table("iris")).key and
          trial.admits(ref(m, "chronos-3-mini"), tabla(t, y)) is None,
          "una tabla con objetivo y sin tiempo no es una serie")


if __name__ == "__main__":
    for parte in (pasos, leer, futuro, pruebas):
        print("-", parte.__name__)
        parte()
    fin()
