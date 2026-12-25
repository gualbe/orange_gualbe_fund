# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Con qué se compara un modelo fundacional en una evaluación.

Una sencilla que no mira los datos, una lineal y unos árboles potenciados, que son lo mejor que se
suele tener sin un modelo fundacional. Todas aprenden, normalizan y rellenan solo con las filas de
aprender de cada corte. Una referencia que no puede con los datos falla, y se dice; no puntúa 0.

CatBoost y statsmodels vienen en las aplicaciones de Orange, pero Orange no los exige: sin ellos se
usa lo más parecido de scikit-learn o del propio add-on, con su nombre.
"""
import time
import warnings
from dataclasses import dataclass

import numpy as np

from . import series, trial
from .core.cancel import check
from .scores import LEVELS

MAJORITY, MEAN = "Always the most frequent class", "Always the mean"
LOGISTIC, LINEAR = "Logistic regression", "Linear regression"
CATBOOST, TREES = "CatBoost", "Gradient boosting (scikit-learn)"
LAST, CYCLE = "Repeat the last value", "Repeat the last cycle"
SMOOTHING, SIMPLE_SMOOTHING = "Exponential smoothing", "Simple exponential smoothing"
_Z = (-1.2815515655446004, -.8416212335729143, -.5244005127080407, -.2533471031357997, 0.,
      .2533471031357997, .5244005127080407, .8416212335729143, 1.2815515655446004)  # de LEVELS
LONG = 2000                    # pasos que mira el suavizado, o tres ciclos si son más


@dataclass
class Guess:
    """Lo que contesta un modelo o una referencia en un corte."""
    value: np.ndarray
    proba: np.ndarray = None
    quantiles: np.ndarray = None
    learn: float = None           # segundos; ``None`` si aprende al predecir
    predict: float = 0.
    loading: float = 0.
    device: str = ""


def has_catboost():
    try:
        import catboost  # noqa: F401
        return True
    except Exception:  # pylint: disable=broad-except
        return False                              # no está, o no se puede cargar


def has_statsmodels():
    try:
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel  # noqa: F401
        return True
    except Exception:  # pylint: disable=broad-except
        return False


def supervised(discrete):
    """Nombres de las referencias de tablas e imágenes, de la más sencilla a la mejor."""
    return [MAJORITY if discrete else MEAN, LOGISTIC if discrete else LINEAR,
            CATBOOST if has_catboost() else TREES]


def forecasting(cyclic):
    """Las de series. Sin ningún ciclo, repetirlo sería repetir el último valor."""
    return [LAST] + ([CYCLE] if cyclic else []) + [
        SMOOTHING if has_statsmodels() else SIMPLE_SMOOTHING]


# -- tablas e imágenes ----------------------------------------------------------------------------

def learn(name, x, y, new, categorical, n, seed=0, should_stop=None):
    """``Guess`` de una referencia que aprende de ``x, y`` y predice ``new``. ``n``: clases, o 0."""
    start = time.perf_counter()
    if name in (MAJORITY, MEAN) or len(np.unique(y)) < 2:
        value, proba = trial._predict_nothing(y, len(new), n)
        q = None if n else np.tile(np.quantile(y, LEVELS), (len(new), 1))
        return Guess(value, proba, q, 0., time.perf_counter() - start)
    if name in (LOGISTIC, LINEAR):
        value, proba = trial._predict_simple(x, y, new, categorical, n)
        return Guess(value, proba, None, time.perf_counter() - start, 0.)
    if name == TREES:                             # las suyas admiten hasta 255 valores
        categorical = [i for i in categorical if not np.nanmax(x[:, i], initial=0) >= 255]
    est, ready = (_catboost if name == CATBOOST else _trees)(categorical, n, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(ready(x), y.astype(int) if n else y, **(
            {"callbacks": [_Stopper(should_stop)]} if name == CATBOOST else {}))
        check(should_stop)
        learnt = time.perf_counter() - start
        if not n:
            value, proba = np.asarray(est.predict(ready(new)), dtype=float).ravel(), None
        else:
            proba = np.zeros((len(new), n))
            proba[:, np.asarray(est.classes_).astype(int).ravel()] = est.predict_proba(ready(new))
            value = proba.argmax(axis=1).astype(float)
    return Guess(value, proba, None, learnt, time.perf_counter() - start - learnt)


class _Stopper:
    def __init__(self, should_stop):
        self.should_stop = should_stop

    def after_iteration(self, info):
        return not (self.should_stop is not None and self.should_stop())


def _catboost(categorical, n, seed):
    """Con sus ajustes de fábrica, que son los que recomiendan sus autores."""
    from catboost import CatBoostClassifier, CatBoostRegressor
    est = (CatBoostClassifier if n else CatBoostRegressor)(
        random_seed=seed, verbose=False, allow_writing_files=False,
        cat_features=list(categorical) or None)

    def ready(x):
        if not categorical:
            return x
        import pandas as pd
        out = pd.DataFrame(x)
        for i in categorical:
            out[i] = np.where(np.isnan(x[:, i]), "?", np.nan_to_num(x[:, i]).astype(int).astype(str))
        return out
    return est, ready


def _trees(categorical, n, seed):
    from sklearn.ensemble import (HistGradientBoostingClassifier as Classifier,
                                  HistGradientBoostingRegressor as Regressor)
    return (Classifier if n else Regressor)(
        random_state=seed, categorical_features=list(categorical) or None), lambda x: x


# -- series ---------------------------------------------------------------------------------------

def forecast(name, many, horizon, should_stop=None):
    """``Guess`` de una referencia para varias series: ``value`` series × pasos, y sus cuantiles."""
    start, value, spread = time.perf_counter(), [], []
    for s in many:
        check(should_stop)
        y, ok = s.values, np.flatnonzero(np.isfinite(s.values))
        y = np.interp(np.arange(len(y)), ok, y[ok])
        ahead = np.arange(1, horizon + 1)
        if name in (LAST, CYCLE):
            cycle = series.period(s) if name == CYCLE else 1
            point = np.resize(y[-cycle:], horizon)
            sd = _typical(y[cycle:] - y[:-cycle]) * np.sqrt((ahead - 1) // cycle + 1)
        elif name == SMOOTHING:
            clear, cycles = series.period(s), s.step.periods
            point, sd = _ets(y[-max(LONG, 3 * max(cycles, default=1)):], clear, cycles, horizon)
        else:
            point, sd = _smooth(y[-LONG:], horizon)
        value.append(point)
        spread.append(point[:, None] + sd[:, None] * np.array(_Z)[None])
    return Guess(np.array(value), None, np.array(spread), 0., time.perf_counter() - start)


def _typical(errors):
    return float(np.sqrt(np.mean(errors ** 2))) if len(errors) else 0.


def _ets(y, clear, cycles, horizon):
    """Suavizado exponencial con o sin tendencia y ciclo, lo que elija el AICc en el pasado.

    ``clear``: el ciclo que se ve a simple vista, o 1; ``cycles``: los que cabe esperar por el
    calendario. Un ciclo débil también se prueba, porque sin él la referencia sería más floja de lo que
    debe y el modelo parecería mejor. Pero statsmodels no cuenta como parámetros los valores iniciales
    del ciclo, y sin contarlos el AICc ve ciclos en puro ruido (con 60 meses, 9 de cada 10 veces): a los
    que no están claros se les cuentan.
    """
    import pandas as pd
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    options = [(o, p) for p in sorted({1, clear, *cycles}) if p == 1 or len(y) >= 2 * p + 3
               for o in ({}, {"trend": "add", "damped_trend": True})]
    best, found, n = np.inf, None, len(y)
    if n >= 10:
        for o, p in options:
            if p > 1:
                o = dict(o, seasonal="add", seasonal_periods=p)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    # ajustar también los valores iniciales tarda 25 veces más con un ciclo de 24
                    fitted = ETSModel(pd.Series(y), initialization_method="heuristic", **o).fit(
                        disp=False, maxiter=200)
                    k = len(fitted.params) + 1 + (0 if p in (1, clear) else p - 1)
                    if n - k - 1 <= 0:
                        continue
                    aicc = -2 * fitted.llf + 2 * k + 2 * k * (k + 1) / (n - k - 1)
                    if not aicc < best:
                        continue
                    ahead = fitted.get_prediction(n, n + horizon - 1).summary_frame(alpha=.2)
                point = ahead["mean"].to_numpy(dtype=float)
                sd = (ahead["pi_upper"].to_numpy(dtype=float) - point) / _Z[-1]
                if np.isfinite(point).all() and np.isfinite(sd).all():
                    best, found = aicc, (point, sd)
            except Exception:  # pylint: disable=broad-except
                continue                          # esa variante no vale para esta serie
    return found or _smooth(y, horizon)


def _smooth(y, horizon):
    """Suavizado exponencial simple: el peso de lo último, el que menos falla en el pasado."""
    best, found = np.inf, None
    for a in np.linspace(.05, 1, 20):
        level, wrong = y[0], np.empty(len(y) - 1)
        for i, v in enumerate(y[1:]):
            wrong[i] = v - level
            level += a * wrong[i]
        error = _typical(wrong)
        if error < best:
            best, found = error, (level, a)
    level, a = found if found else (y[-1], 1.)
    sd = (best if np.isfinite(best) else 0.) * np.sqrt(1 + np.arange(horizon) * a ** 2)
    return np.full(horizon, level), sd
