# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Foundation Forecaster: abanico, varias series, covariables, y su modelo en Timeseries o sin él."""
import os
import pickle
import subprocess
import sys
import time

import numpy as np

import _qt
from _util import check, fin, lanza
from _modelos import ref, usa
from test_series import fechas, habiles, tabla

from Orange.data import ContinuousVariable, Domain, Table

from orangecontrib.orange_gualbe_fund import api, forecaster, i18n
from orangecontrib.orange_gualbe_fund.widgets.owfoundationforecaster import OWFoundationForecaster

try:
    from orangecontrib.timeseries import Timeseries
except ImportError:
    Timeseries = None


def da(w, datos, futuro=None, modelo=None):
    w.set_data(datos)
    w.set_future(futuro)
    w.set_model(modelo)
    w.handleNewSignals()
    return _qt.espera(w)


def error(w):
    return str(w.Error.failure) if w.Error.failure.is_shown() else ""


def mensual(n=120):
    azar = np.random.default_rng(0)
    return tabla(fechas("2015-01", n, "M"),
                 100 + 20 * np.sin(np.arange(n) * np.pi / 6) + azar.normal(0, 2, n))


def salidas():
    m = usa("chronos-3-mini")
    w, sale = _qt.abre(OWFoundationForecaster)
    w.restart()
    check(isinstance(sale["model"], forecaster.SeriesModel) and sale["forecast"] is None,
          "sin datos sale el modelo por defecto")
    check(da(w, mensual()) and not error(w), "pronostica")
    t = sale["forecast"]
    nombres = [v.name for v in t.domain.attributes]
    check(nombres == ["t", "y (forecast)", "y (80%CI low)", "y (80%CI high)"] and len(t) == 12,
          "una fila por paso, con su intervalo: %s" % nombres)
    x = t.X.astype("float")
    check((x[:, 2] <= x[:, 1]).all() and (x[:, 1] <= x[:, 3]).all() and
          np.datetime64(int(x[0, 0]), "s") == np.datetime64("2025-01-01"),
          "el intervalo contiene el pronóstico, que empieza un mes después del último dato")
    check("Repeat the last cycle" in w.note.text() and "hidden values" in w.note.text(),
          "con la prueba, junto a sus referencias")
    pedidos = m.client.pedidos[-2:]
    largas = [p[2]["target/0"].shape[1] for p in pedidos]
    check(largas == [120, 108], "la prueba no ve el final escondido %s" % largas)
    w.show()
    w.resize(640, 430)
    _qt.eventos(20)
    area = w.note.parentWidget().parentWidget()
    check(w.chart.height() >= 140 and (area.verticalScrollBar().maximum() > 0 or
                                       area.height() >= w.note.height()),
          "en una ventana pequeña el texto se desplaza, sin cortarse")
    w.hide()
    w.horizon_spin.setValue(24)
    _qt.espera(w)
    check(len(sale["forecast"]) == 24, "otro horizonte")
    w.level_combo.setCurrentIndex(3)
    w.level_combo.activated.emit(3)
    _qt.espera(w)
    check(sale["forecast"].domain.attributes[2].ci_percent == 95, "otro intervalo")
    da(w, None)
    check(sale["forecast"] is None and w.found is None and w.chart.isHidden(),
          "sin datos no queda nada viejo")
    w.send_report()
    _qt.cierra(w)


def casos():
    m = usa("chronos-3-mini", "chronos-2-small")
    w, sale = _qt.abre(OWFoundationForecaster)
    t, y = fechas("2024-01-01", 60, "D"), np.arange(60.)
    orden = np.random.default_rng(0).permutation(60)
    sin = np.delete(orden, np.flatnonzero(orden == 30))
    da(w, tabla(t[sin], y[sin]))
    check(not error(w) and "sorted" in w.note.text() and "missing" in w.note.text() and
          np.isnan(m.client.pedidos[-1][2]["target/0"]).sum() == 1,
          "desordenada y con huecos: se ordena, el hueco se respeta y se dice")
    da(w, tabla(habiles("2024-01-01", 45), y[:45]))       # acaba en viernes
    dias = sale["forecast"].X[:5, 0].astype("datetime64[s]").astype("datetime64[D]")
    check(list(dias.astype(str)) == ["2024-03-%02d" % i for i in range(4, 9)] and
          "weekends" in w.note.text(), "de días laborables: sin fines de semana, y se dice")
    grupo = ["a"] * 60 + ["b"] * 25 + ["c"] * 2
    d = tabla(np.r_[t, t[:25], t[:2]], np.r_[y, y[:25] * 2, 1, 2], grupo)
    da(w, d)
    f = sale["forecast"]
    check(w.group_combo.currentText() == "g" and len(f) == 24 and f.domain.metas[0].name == "g"
          and not w.series_combo.isHidden() and w.series_combo.count() == 2,
          "varias series de distinta largura: reconoce la columna que las separa")
    check(f.X[0, 0] == t[59] + 86400 and f.X[12, 0] == t[24] + 86400,
          "cada una sigue desde su último dato")
    w.series_combo.setCurrentIndex(1)
    w._other_series(1)
    check(w.shown == 1 and "left out: c" in w.note.text(), "la muy corta se queda fuera y se dice")
    w._other_group(0)
    _qt.espera(w)
    check(w.group == "" and len(w.found.many.series) == 1 and "repeat" in w.note.text(),
          "se puede quitar la agrupación")
    w.group = None
    da(w, tabla(t, np.full(60, 5.)))
    check(not error(w) and (sale["forecast"].X[:, 1] == 5).all(), "constante")
    da(w, tabla(t[:4], y[:4]))
    check(not error(w) and len(sale["forecast"]) == 12 and "too short" in w.note.text(),
          "muy corta: hay pronóstico, y dice por qué no se puede probar")
    for datos, trozo, que in ((tabla(t[:2], y[:2]), "too short", "2 valores"),
                              (tabla(t, y)[:0], "too short", "0 filas"),
                              (Table("zoo").transform(Domain(Table("zoo").domain.attributes[:3])),
                               "no numeric", "sin columnas numéricas")):
        da(w, datos)
        check(trozo in error(w) and sale["forecast"] is None and w.found is None,
              "%s: %s" % (que, error(w)))
    sin_tiempo = Table.from_numpy(Domain([ContinuousVariable("y")]), y[:, None])
    da(w, sin_tiempo)
    check(sale["forecast"].domain.attributes[0].name == "step" and sale["forecast"].X[0, 0] == 61
          and "one step per row" in w.time_note.text(), "sin columna de tiempo: por filas")
    da(w, mensual(), None, ref(usa("tabiclv2", "chronos-3-mini"), "tabiclv2"))
    check("not a model for time series" in error(w) and sale["model"] is None,
          "un modelo de tablas: %s" % error(w))
    _qt.cierra(w)


def covariables():
    m = usa("chronos-3-mini")
    w, sale = _qt.abre(OWFoundationForecaster, {"horizon": 5})
    t = fechas("2024-01-01", 70, "D")
    y, p = np.arange(60.), np.arange(70.) % 7
    d = tabla(t[:60], y, precio=p[:60])
    futuro = tabla(t[60:], np.full(10, np.nan), precio=p[60:])
    da(w, d)
    check(w.covariate_list.chosen() == [] and not m.client.pedidos[-1][1]["past"],
          "sin elegirlas no se usan")
    da(w, d, futuro)
    pedido = m.client.pedidos[-2]
    check(w.covariate_list.chosen() == ["precio"] and pedido[1]["future"] == ["precio"] and
          list(pedido[2]["future/0"][0]) == list(p[60:65]) and "precio" in w.note.text(),
          "si se conectan las futuras, se usan")
    w.horizon_spin.setValue(12)
    _qt.espera(w)
    pedido = m.client.pedidos[-2]
    check(pedido[1]["past"] == ["precio"] and not pedido[1]["future"] and
          "only its past" in w.note.text(), "incompletas: solo su pasado, y lo dice")
    w.horizon_spin.setValue(5)
    todo = tabla(t, np.r_[y, np.full(10, np.nan)], precio=p)
    w.covariates = ["precio"]
    da(w, todo)
    pedido = m.client.pedidos[-2]
    check(pedido[1]["future"] == ["precio"] and list(pedido[2]["future/0"][0]) == list(p[60:65])
          and pedido[2]["target/0"].shape[1] == 60,
          "en la misma tabla: las filas del final sin valor son el futuro")
    guardado = w.settingsHandler.pack_data(w)
    check(guardado["covariates"] == ["precio"] and len(str(guardado)) < 2000, "se guardan")
    _qt.cierra(w)


def cambios():
    m = usa("chronos-3-mini")
    w, sale = _qt.abre(OWFoundationForecaster)
    m.client.tarda = 10
    w.set_data(mensual())
    w.handleNewSignals()
    _qt.eventos(20)
    w.stop()
    check(w.task is None and w.found is None and sale["forecast"] is None, "parar")
    w.restart()
    _qt.eventos(20)
    m.client.tarda = 0
    da(w, mensual(48))
    check(len(w.found.many.series[0].values) == 48, "otros datos a mitad: solo los nuevos")
    m.client.falla = api.WorkerError("The model failed: {}", "x")
    w.restart()
    _qt.espera(w)
    check("model failed" in error(w) and w.found is None and sale["forecast"] is None,
          "un fallo se enseña con su causa")
    m.client.falla, m.client.tarda = None, 10
    w.restart()
    _qt.eventos(10)
    t = time.monotonic()
    _qt.cierra(w)
    check(time.monotonic() - t < 2, "cerrar a mitad no espera")
    m = usa(motor=api.MISSING)
    w, sale = _qt.abre(OWFoundationForecaster)
    da(w, mensual())
    check(sale["model"] is None and not m.engine.llamadas and "not ready" in w.note.text() and
          not w.model_box.box.isHidden(), "sin motor ni modelo: lo dice y no descarga nada")
    i18n.set_language("es")
    w.retranslate_dynamic()
    check("no está listo" in w.note.text(), "español")
    i18n.set_language("en")
    _qt.cierra(w)


def modelo():
    m = usa("chronos-3-mini")
    s = forecaster.SeriesModel(ref(m, "chronos-3-mini"))
    y = np.sin(np.arange(50.))
    a = s.fit(y).predict(4, alpha=.2)
    check(np.shape(a) == (3, 4) and (a[1] <= a[0]).all() and (a[0] <= a[2]).all(),
          "fit y predict con una serie")
    copia = s.copy()
    check(np.array_equal(pickle.loads(pickle.dumps(s)).predict(4), s.predict(4)) and
          copia.ref == s.ref, "se copia y se guarda")
    d = mensual()
    reloj = d.domain["t"].copy()
    reloj.attributes = {"origin": "/Users/alguien/fotos"}
    d = Table.from_numpy(Domain([reloj], d.domain["y"]), d.X[:, :1], d.X[:, 1])
    con = forecaster.SeriesModel(s.ref).fit(d)
    b = pickle.dumps(con)
    check(b"/Users/" not in b and np.array_equal(pickle.loads(b).predict(4), con.predict(4)),
          "guardado no lleva rutas")
    lanza(api.ModelError, lambda: s.fit(y[:2]), "muy corta", "too short")
    lanza(api.ModelError, s.fittedvalues, "no tiene valores ajustados")
    if Timeseries is None:
        print("     (sin Orange3-Timeseries)")
        return
    from Orange.widgets.widget import Output  # noqa: F401
    from orangecontrib.timeseries import ARIMA, model_evaluation
    from orangecontrib.timeseries.widgets.owmodelevaluation import OWModelEvaluation
    from orangecontrib.timeseries.widgets.owlinechart import OWLineChart
    aire = Timeseries.from_file("airpassengers")
    r = model_evaluation(aire, [s.copy(), ARIMA((1, 1, 1))], 3, 4)
    check(r[1][0] == "Chronos-3 mini" and r[1][1] != "err" and r[2][1] == "err",
          "Model Evaluation lo mide, y no inventa valores ajustados")
    w, _ = _qt.abre(OWModelEvaluation)
    w.set_data(aire)
    w.set_model(s, 1)
    w.handleNewSignals()
    check(not w.Error.unexpected_error.is_shown() and w.model.rowCount() == 2,
          "también en su widget")
    f, sale = _qt.abre(OWFoundationForecaster)
    da(f, aire)
    p = sale["forecast"]
    check(isinstance(p, Timeseries) and p.time_variable.name == aire.time_variable.name,
          "el pronóstico es una Timeseries")
    g, _ = _qt.abre(OWLineChart)
    g.set_data(aire)
    g.set_forecast(p)
    g.handleNewSignals() if hasattr(g, "handleNewSignals") else None
    _qt.eventos()
    check(p.domain[1].ci_attrs[0] in p.domain, "y Line Chart lo recibe con su intervalo")
    _qt.cierra(w, f, g)


SIN = """
import sys
sys.path.insert(0, %r)
class No:
    def find_spec(self, name, *a):
        if name.startswith(("orangecontrib.timeseries", "statsmodels")):
            raise ImportError(name)
sys.meta_path.insert(0, No())
import numpy as np
from _util import check, fin
from _modelos import usa, ref
from orangecontrib.orange_gualbe_fund import forecaster
m = usa("chronos-3-mini")
s = forecaster.SeriesModel(ref(m, "chronos-3-mini"))
from Orange.data import Table
t = s.fit(np.arange(30.)).predict(3, as_table=True)
check(forecaster.SeriesModel.__mro__[1] is object and len(t) == 3 and s.max_order == 3 and
      s.copy().predict(2).shape == (3, 2), "sin Timeseries también funciona")
from test_foundationforecaster import salidas
salidas()
fin()
"""


def sin_timeseries():
    r = subprocess.run([sys.executable, "-c", SIN % os.path.dirname(os.path.abspath(__file__))],
                       capture_output=True, text=True, timeout=100)
    check(r.returncode == 0 and "0 fallos" in r.stdout, "sin Timeseries instalado: %s" % (
        r.stdout.strip().splitlines() or [r.stderr[-300:]])[-1])


if __name__ == "__main__":
    for parte in (salidas, casos, covariables, cambios, modelo, sin_timeseries):
        print("-", parte.__name__)
        parte()
    fin()
