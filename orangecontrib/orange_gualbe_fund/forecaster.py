# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Pronósticos con modelos fundacionales: la tabla que sale y el modelo de series de Orange.

``SeriesModel`` es un modelo de Orange3-Timeseries si ese add-on está instalado, y funciona igual
si no está. La señal lleva siempre esta clase: así no depende de lo que haya instalado.
"""
from dataclasses import dataclass, field

import numpy as np

from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table

from . import images, known, runtime, series
from .core.adapters.base import ModelError
from .core.catalog import SERIES
from .core.reference import ModelRef

try:
    from orangecontrib.timeseries.models import _BaseModel as _Base
except Exception:  # pylint: disable=broad-except
    _Base = object                      # sin Timeseries, o con una versión que no se entiende

FORMAT = 1


@dataclass
class Forecast:
    """Pronóstico de varias series. ``low`` y ``high`` son los extremos del intervalo."""
    many: series.Many
    times: list                          # un vector por serie
    point: np.ndarray                    # series × pasos
    low: np.ndarray
    high: np.ndarray
    inner: tuple                         # (bajo, alto) del intervalo del 50 %
    confidence: int
    notes: list = field(default_factory=list)
    device: str = ""
    seconds: float = 0.


def levels(confidence):
    """Cuantiles que se piden para un intervalo del ``confidence`` %."""
    edge = round((1 - confidence / 100) / 2, 6)
    return [edge, .25, .5, .75, round(1 - edge, 6)]


def forecast(ref, many, horizon, confidence=80, future=None, device="auto", progress=None,
             should_stop=None):
    """``Forecast`` de unas series. ``future``: lo que se sabe del futuro de cada una."""
    if ref.data != SERIES:
        raise ModelError("{} is not a model for time series.", ref.name)
    runtime.require(ref)
    asked = levels(confidence)
    answer = runtime.models().predict_series(
        ref.version, series.request(many.series, future), int(horizon), quantiles=asked,
        device=device, progress=progress, should_stop=should_stop)
    q = np.sort(np.asarray(answer.arrays["quantiles"], dtype=float), axis=2)
    notes = list(answer.warnings)
    said = known.message(ref, known.of_series(ref, known.after([s.values for s in many.series])),
                         True)
    if said is not None:
        notes.append(said)
    return Forecast(many, [s.step.after(s.times[-1], horizon) for s in many.series],
                    np.asarray(answer.arrays["prediction"], dtype=float), q[:, :, 0], q[:, :, -1],
                    (q[:, :, 1], q[:, :, 3]), confidence, notes, answer.device,
                    answer.seconds)


def known_future(data, many, future, horizon, covariates, group):
    """Covariables conocidas en el horizonte: las de la tabla ``future`` o, si no hay, las de las
    filas de los propios datos que siguen al último valor conocido."""
    if future is None:
        if not covariates:
            return [{} for _ in many.series], []
        if many.time is None:
            if group is not None or len(many.series) > 1:
                return [{} for _ in many.series], []
            future = data[int(many.series[0].times[-1]):]
            if not len(future):
                return [{}], []
        else:
            clock = data.get_column(many.time).astype(float)
            last = min(s.times[-1] for s in many.series)
            if not np.nanmax(clock) > last:
                return [{} for _ in many.series], []
            future = data
    return series.future_covariates(many, horizon, future, covariates, many.time, group)


def _interval_names(target, confidence):
    return ("%s (forecast)" % target, "%s (%d%%CI low)" % (target, confidence),
            "%s (%d%%CI high)" % (target, confidence))


def _columns(target, confidence, decimals):
    """Las tres columnas de una serie, como las de los modelos de Timeseries: Line Chart las
    reconoce."""
    mean, low, high = (ContinuousVariable(n, number_of_decimals=decimals)
                       for n in _interval_names(target, confidence))
    low.ci_percent = high.ci_percent = confidence
    mean.ci_attrs = (low, high)
    return mean, low, high


def as_table(found, data, group=None):
    """Una fila por instante (y por grupo): el pronóstico y su intervalo para cada columna."""
    many = found.many
    targets = list(dict.fromkeys(s.target for s in many.series))
    labels = list(dict.fromkeys(s.group for s in many.series))
    attrs = {t: _columns(t, found.confidence, max(data.domain[t].number_of_decimals, 2))
             for t in targets}
    rows = {}                                      # (grupo, instante) -> valores
    for i, s in enumerate(many.series):
        k = 3 * targets.index(s.target)
        for j, t in enumerate(found.times[i]):
            row = rows.setdefault((labels.index(s.group), t), np.full(3 * len(targets), np.nan))
            row[k:k + 3] = found.point[i, j], found.low[i, j], found.high[i, j]
    order = sorted(rows)
    clock = many.time if many.time is not None else ContinuousVariable(
        "step", number_of_decimals=0)
    # primero los valores y después los extremos, como en Timeseries
    columns = [attrs[t][n] for n in range(3) for t in targets]
    place = [3 * i + n for n in range(3) for i in range(len(targets))]
    x = [[t] + [rows[g, t][p] for p in place] for g, t in order]
    metas, m = [], None
    if group is not None:
        if group.is_discrete:
            metas = [DiscreteVariable(group.name, group.values)]
            m = np.array([[float(group.values.index(labels[g]))] for g, _ in order], dtype=object)
        else:
            metas = [StringVariable(group.name)]
            m = np.array([[labels[g]] for g, _ in order], dtype=object)
    out = Table.from_numpy(Domain([clock] + columns, None, metas), np.array(x, dtype=float), None, m)
    out.name = "%s (forecast)" % data.name
    return _timeseries(out, clock) if group is None else out


def _timeseries(table, clock):
    if _Base is object:
        return table
    try:
        from orangecontrib.timeseries import Timeseries
        return Timeseries.from_data_table(table, clock)
    except Exception:  # pylint: disable=broad-except
        return table


class SeriesModel(_Base):
    """El modelo como los de Timeseries: ``fit`` guarda la serie, y ``predict`` pronostica.

    Con ``covariates`` se usa el pasado de esas columnas. Sus valores futuros se dan en ``exog``.
    """
    REQUIRES_STATIONARY = False

    def __init__(self, ref, device="auto", covariates=()):
        if _Base is not object:
            super().__init__()
        self.ref, self.device, self.covariates = ref, device, tuple(covariates)
        self.name, self.order, self.results = ref.name, (series.MIN_STEPS,), None
        self._endog, self._exog = None, None

    def __str__(self):
        return self.ref.name

    def __getstate__(self):
        return dict(images.without_origin(self.__dict__), ref=self.ref.to_dict(), fund_format=FORMAT)

    def __setstate__(self, state):
        state = dict(state)
        if state.pop("fund_format", None) != FORMAT:
            raise ModelError("This model needs a newer version of the add-on.")
        state["ref"] = ModelRef.from_dict(state["ref"])
        self.__dict__.update(state)

    def fit(self, endog, exog=None):
        self._table_timevar = self._table_timevals = None
        self._table_name, self._table_var_names = "", None
        if isinstance(endog, Table):
            data, target = endog, endog.domain.class_var
            if target is None:
                raise ModelError("The data has no target: choose one with Select Columns.")
            self._table_name, self._table_var_names = data.name, [target.name]
            clock = series.time_variable(data)
            if clock is not None:
                self._table_timevar, self._table_timevals = clock, data.get_column(clock)
            endog = data.get_column(target).astype(float)
            names = [n for n in self.covariates if n in data.domain and n != target.name]
            exog = np.column_stack([data.get_column(n).astype(float) for n in names]) \
                if names else None
        y = np.asarray(endog, dtype=float)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1:
            raise ModelError("This model forecasts one series at a time.")
        known = np.flatnonzero(np.isfinite(y))
        if len(known) < series.MIN_STEPS:
            raise ModelError("The series are too short: at least {} values are needed.",
                             series.MIN_STEPS)
        a, b = known[0], known[-1] + 1
        self._endog = y[a:b]
        self._exog = None if exog is None else np.asarray(exog, dtype=float).reshape(
            len(y), -1)[a:b]
        self.results = "fitted"
        return self

    def _predict(self, steps, exog, alpha):
        """``(pronóstico, bajo, alto)``. Las covariables de ``exog`` son las del horizonte."""
        past = {} if self._exog is None else {
            "x%d" % i: c for i, c in enumerate(self._exog.T) if np.isfinite(c).any()}
        future = {}
        if exog is not None and past:
            ahead = np.asarray(exog, dtype=float).reshape(steps, -1)
            future = {k: ahead[:, int(k[1:])] for k in past
                      if np.isfinite(ahead[:, int(k[1:])]).all()}
        n = len(self._endog)
        one = series.One("", "", "", np.arange(1., n + 1), self._endog, series.Step("rows", 1.), past)
        runtime.require(self.ref)
        known.refuse(self.ref, known.of_series(self.ref, known.after([self._endog])), True)
        answer = runtime.models().predict_series(
            self.ref.version, series.request([one], [future]), int(steps),
            quantiles=[alpha / 2, .5, 1 - alpha / 2], device=self.device, **runtime.hooks())
        runtime.tell(answer.warnings)
        q = np.sort(answer.arrays["quantiles"][0], axis=1)
        return np.vstack([answer.arrays["prediction"][0], q[:, 0], q[:, 2]])

    def fittedvalues(self, as_table=False):
        raise ModelError("This model is not fitted to the data: it has no fitted values.")

    def residuals(self, as_table=True):
        return self.fittedvalues()

    if _Base is object:                          # lo que en otro caso pone Timeseries
        def predict(self, steps=1, exog=None, *, alpha=.05, as_table=False):
            if self.results is None:
                raise ModelError("Fit the model to a series first.")
            out = self._predict(steps, exog, alpha)
            if not as_table:
                return out
            names = self._table_var_names or ["y"]
            table = Table.from_numpy(Domain(_columns(names[0], int(round((1 - alpha) * 100)), 3)),
                                     out.T)
            table.name = "%s (%s forecast)" % (self._table_name, self)
            return table

        @property
        def max_order(self):
            return max(self.order, default=0)

        def copy(self):
            from copy import deepcopy
            return deepcopy(self)

        def clear(self):
            self.results = self._endog = self._exog = None


def guess_group(data, time):
    """La columna que separa las series cuando los instantes se repiten, o ``None``."""
    if time is None:
        return None
    t = data.get_column(time).astype(float)
    t = t[~np.isnan(t)]
    if len(np.unique(t)) == len(t):
        return None
    for v in groups(data):
        pairs = np.column_stack([data.get_column(time).astype(float), series.codes(data, v)[1]])
        pairs = pairs[~np.isnan(pairs[:, 0])]
        known = pairs[~np.isnan(pairs[:, 1])]      # las filas sin valor no son otra serie
        if 2 * len(known) > len(pairs) and len(np.unique(known, axis=0)) == len(known) \
                and len(np.unique(known[:, 1])) < len(known):
            return v
    return None


def groups(data):
    """Columnas que pueden decir de qué serie es cada fila."""
    d = data.domain
    return [v for v in d.class_vars + d.metas + d.attributes if v.is_discrete or v.is_string]
