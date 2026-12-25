# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Las medidas de una evaluación, y si una diferencia es más que azar.

Todas se calculan en cada corte por separado y se enseña su media: es lo mismo que usa la prueba
estadística, así que la diferencia que se prueba es la que se ve. En un corte en que una medida no
existe (el AUC con una sola clase, el R² de un objetivo constante) falta, y no cuenta como 0.
"""
import math
from dataclasses import dataclass

import numpy as np

from .core.catalog import CLASSIFICATION, FORECAST, REGRESSION

LEVELS = tuple(round(.1 * i, 1) for i in range(1, 10))     # cuantiles que se piden
CONFIDENCE = 80                                            # el intervalo que forman los extremos
BINS = 10
MIN_CUTS = 5                   # con menos cortes no se da un valor p
MIN_SERIES = 8                 # ni con menos series
_EPS = np.finfo(np.float64).eps

# medida -> (nombre, si es mejor que sea más alta; ``None``: ni lo uno ni lo otro)
METRICS = {
    "auc": ("AUC", True), "mcc": ("MCC", True), "f1": ("F1", True),
    "accuracy": ("Accuracy", True), "logloss": ("Log loss", False),
    "brier": ("Brier score", False), "ece": ("Calibration error", False),
    "rmse": ("RMSE", False), "mae": ("Mean error (MAE)", False), "r2": ("R²", True),
    "mase": ("Relative error (MASE)", False), "smape": ("sMAPE", False),
    "pinball": ("Quantile loss", False), "coverage": ("Interval coverage", None),
    "width": ("Interval width", None)}
OF_TASK = {
    CLASSIFICATION: ("auc", "mcc", "f1", "accuracy", "logloss", "brier", "ece"),
    REGRESSION: ("rmse", "mae", "r2", "pinball", "coverage", "width"),
    FORECAST: ("mase", "smape", "mae", "pinball", "coverage", "width")}
# por cuáles se puede comparar; la primera, si no se elige
MAIN = {CLASSIFICATION: ("auc", "logloss", "mcc", "f1", "accuracy", "brier"),
        REGRESSION: ("rmse", "mae", "r2"), FORECAST: ("mase", "smape")}


def better(metric, a, b):
    """Cuánto mejora ``a`` a ``b``: positivo si es mejor, sea la medida del sentido que sea."""
    return a - b if METRICS[metric][1] else b - a


# -- tablas e imágenes ----------------------------------------------------------------------------

def _auc(y, proba):
    """Como Orange: con más de dos clases, la media de cada una frente al resto, con su peso."""
    from sklearn.metrics import roc_auc_score
    seen, cases = np.unique(y, return_counts=True)
    if len(seen) < 2:
        return None
    if proba.shape[1] == 2:
        return float(roc_auc_score(y == 1, proba[:, 1]))
    weights = cases * (len(y) - cases)
    each = [roc_auc_score(y == k, proba[:, int(k)]) for k in seen]
    return float(np.average(each, weights=weights))


def reliability(y, proba, bins=BINS):
    """``(confianza media, parte acertada, filas)`` por tramos de la confianza en lo predicho."""
    sure, right = proba.max(axis=1), proba.argmax(axis=1) == y
    place = np.clip((sure * bins).astype(int), 0, bins - 1)
    rows = np.bincount(place, minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.bincount(place, sure, bins) / rows, np.bincount(place, right, bins) / rows, rows)


def classification(y, value, proba):
    from sklearn.metrics import f1_score, matthews_corrcoef
    y = np.asarray(y, dtype=int)
    value = np.asarray(value, dtype=int)
    rows = np.arange(len(y))
    out = {"auc": _auc(y, proba), "accuracy": float((value == y).mean()),
           "f1": float(f1_score(y, value, average="weighted", zero_division=0)),
           "mcc": float(matthews_corrcoef(y, value)) if len(np.unique(y)) > 1 else None,
           "logloss": float(-np.log(np.clip(proba[rows, y], _EPS, 1 - _EPS)).mean())}
    hit = np.zeros_like(proba)
    hit[rows, y] = 1
    # entre 0 y 1, también con más de dos clases
    out["brier"] = float(((proba - hit) ** 2).sum(axis=1).mean() / 2)
    sure, right, n = reliability(y, proba)
    out["ece"] = float(np.nansum(np.abs(sure - right) * n) / len(y))
    return {k: v for k, v in out.items() if v is not None}


def pinball(y, quantiles, levels=LEVELS):
    """Pérdida de cuantiles de cada valor, media de todos los niveles."""
    error = np.asarray(y)[..., None] - quantiles
    levels = np.asarray(levels)
    return np.maximum(levels * error, (levels - 1) * error).mean(axis=-1)


def regression(y, value, quantiles=None):
    y, value = np.asarray(y, dtype=float), np.asarray(value, dtype=float)
    square, spread = float(((y - value) ** 2).mean()), float(np.var(y))
    out = {"rmse": square ** .5, "mae": float(np.abs(y - value).mean())}
    if spread > 0:
        out["r2"] = 1 - square / spread
    if quantiles is not None:
        low, high = quantiles[:, 0], quantiles[:, -1]
        out.update(pinball=float(pinball(y, quantiles).mean()), width=float((high - low).mean()),
                   coverage=float(((y >= low) & (y <= high)).mean()))
    return out


# -- una sola medida, muchas veces ----------------------------------------------------------------

def _ranks(positive, score):
    """``AUC(cuántas veces sale cada fila)``, con las filas ordenadas una sola vez. Las cuentas son
    las de scikit-learn, en el mismo orden, para que salga el mismo número."""
    order = np.argsort(-score, kind="stable")
    ends = np.append(np.flatnonzero(np.diff(score[order])), len(score) - 1)
    positive = positive[order].astype(float)

    def area(times):
        times = times[order]
        true, seen = np.cumsum(times * positive)[ends], np.cumsum(times)[ends]
        new = np.diff(seen, prepend=0) > 0                  # valores que han salido
        true, false = true[new], seen[new] - true[new]
        if not true[-1] or not false[-1]:
            return np.nan
        if len(true) > 2:                                   # solo donde la curva se dobla
            turn = np.ones(len(true), dtype=bool)
            turn[1:-1] = (np.diff(false, 2) != 0) | (np.diff(true, 2) != 0)
            true, false = true[turn], false[turn]
        y, x = np.append(0., true) / true[-1], np.append(0., false) / false[-1]
        return float((np.diff(x) * (y[1:] + y[:-1]) / 2.).sum())
    return area


def _confusion(main, y, value):
    """MCC o F1, a partir de cuántas filas hay de cada clase y predichas como cada una."""
    k = int(max(y.max(), value.max())) + 1
    both = y * k + value

    def of(some):
        table = np.bincount(both[some], minlength=k * k).reshape(k, k)
        real, said = table.sum(axis=1).astype(float), table.sum(axis=0).astype(float)
        right = np.diagonal(table).astype(float)
        if main == "f1":
            used = real + said > 0
            each = 2 * right[used] / (real + said)[used]
            return float(np.average(each, weights=real[used]))
        if (real > 0).sum() < 2:
            return np.nan
        n = said.sum()
        spread = (n ** 2 - said @ said) * (n ** 2 - real @ real)
        return float((right.sum() * n - real @ said) / np.sqrt(spread)) if spread else 0.
    return of


def single(main, y, value, proba=None):
    """``f(filas)`` con la medida ``main`` de esas filas, repetidas o no; NaN donde no existe.

    Da lo mismo que ``classification`` y ``regression``, que calculan todas, pero en microsegundos:
    es lo que hace falta para medir miles de veces cambiando las filas al azar.
    """
    if proba is None:
        y, value = np.asarray(y, dtype=float), np.asarray(value, dtype=float)
        if main == "mae":
            wrong = np.abs(y - value)
            return lambda some: float(wrong[some].mean())
        square = (y - value) ** 2
        if main == "rmse":
            return lambda some: float(square[some].mean()) ** .5

        def r2(some):
            spread = float(np.var(y[some]))
            return 1 - float(square[some].mean()) / spread if spread > 0 else np.nan
        return r2
    y, value, rows = np.asarray(y, dtype=int), np.asarray(value, dtype=int), np.arange(len(y))
    if main == "accuracy":
        right = value == y
        return lambda some: float(right[some].mean())
    if main == "logloss":
        logs = np.log(np.clip(proba[rows, y], _EPS, 1 - _EPS))
        return lambda some: float(-logs[some].mean())
    if main == "brier":
        hit = np.zeros_like(proba)
        hit[rows, y] = 1
        wrong = ((proba - hit) ** 2).sum(axis=1)
        return lambda some: float(wrong[some].mean() / 2)
    if main != "auc":
        return _confusion(main, y, value)
    if proba.shape[1] == 2:
        area = _ranks(y == 1, proba[:, 1])
        return lambda some: area(np.bincount(some, minlength=len(y)))
    areas = {k: _ranks(y == k, proba[:, k]) for k in np.unique(y)}

    def auc(some):
        cases, times = np.bincount(y[some]), np.bincount(some, minlength=len(y))
        seen = np.flatnonzero(cases)
        if len(seen) < 2:
            return np.nan
        cases = cases[seen]
        return float(np.average([areas[k](times) for k in seen],
                                weights=cases * (len(some) - cases)))
    return auc


# -- series ---------------------------------------------------------------------------------------

def scale(past):
    """Cuánto cambia una serie de un paso al siguiente: la unidad del MASE. 0 si es constante."""
    jumps = np.abs(np.diff(past))
    return float(np.nanmean(jumps)) if np.isfinite(jumps).any() else 0.


def forecast(real, value, unit, quantiles=None):
    """Las de un pronóstico de una serie. Los pasos sin valor real no cuentan."""
    real, value = np.asarray(real, dtype=float), np.asarray(value, dtype=float)
    ok = np.isfinite(real)
    if not ok.any():
        return {}
    wrong, both = np.abs(real - value)[ok], (np.abs(real) + np.abs(value))[ok]
    share = np.divide(2 * wrong, both, out=np.zeros_like(wrong), where=both > 0)
    out = {"mae": float(wrong.mean()), "smape": float(share.mean())}
    if unit > 0:
        out["mase"] = out["mae"] / unit
    if quantiles is not None:
        low, high = quantiles[ok, 0], quantiles[ok, -1]
        out["coverage"] = float(((real[ok] >= low) & (real[ok] <= high)).mean())
        if unit > 0:
            out["pinball"] = float(pinball(real[ok], quantiles[ok]).mean()) / unit
            out["width"] = float((high - low).mean()) / unit
    return out


# -- significación --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Difference:
    """Lo que un modelo mejora a otro (positivo: mejor), con su intervalo del 95 %.

    ``p`` es ``None`` cuando no hay bastante para concluir, y ``why`` dice por qué: "few" (pocos
    cortes o series) o "equal" (la diferencia no varía de uno a otro).
    """
    value: float
    low: float = None
    high: float = None
    p: float = None
    n: int = 0
    why: str = ""

    @property
    def sure(self):
        """1 si mejora con seguridad, -1 si empeora con seguridad y 0 si no se sabe."""
        return 0 if self.p is None or self.p >= .05 else 1 if self.value > 0 else -1


def _student(d, extra, enough):
    from scipy.stats import t
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if not n:
        return None
    mean = float(d.mean())
    if n < enough:
        return Difference(mean, n=n, why="few")
    sd = float(d.std(ddof=1))
    if sd <= 1e-12 * max(1., float(np.abs(d).max())):
        return Difference(mean, n=n, why="equal")
    error = sd * math.sqrt(1 / n + extra)
    margin = float(t.ppf(.975, n - 1)) * error
    return Difference(mean, mean - margin, mean + margin,
                      float(2 * t.sf(abs(mean) / error, n - 1)), n)


def of_cuts(d, train, test):
    """Diferencia entre dos modelos medidos en los mismos cortes: ``d``, ``train`` y ``test`` llevan
    un valor por corte.

    Los cortes comparten filas para aprender, así que sus diferencias se parecen más de lo que
    supone la prueba t y esta vería mejoras donde no las hay. Nadeau y Bengio (2003) lo corrigen
    ampliando la varianza: ``1/k + n_prueba/n_aprender`` en vez de ``1/k``.
    """
    ratio = np.mean(np.asarray(test, dtype=float) / np.asarray(train, dtype=float))
    return _student(d, float(ratio), MIN_CUTS)


def of_series(d):
    """Diferencia entre dos modelos en las mismas series: ``d`` lleva un valor por serie.

    Los errores de una misma serie, de un paso al siguiente y de un origen al siguiente, van
    juntos: contarlos por separado daría una seguridad falsa. Aquí cada serie cuenta una vez, con
    la media de todos sus orígenes, y la prueba t es entre series. Por eso con una sola serie, o con
    pocas, no se concluye.
    """
    return _student(d, 0., MIN_SERIES)


def holm(p):
    """Valores p corregidos por hacer varias comparaciones a la vez (Holm). ``None`` se queda."""
    known = sorted((v, i) for i, v in enumerate(p) if v is not None)
    out, last = list(p), 0.
    for n, (v, i) in enumerate(known):
        last = max(last, min(1., v * (len(known) - n)))
        out[i] = last
    return out
