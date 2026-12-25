# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Series temporales en tablas de Orange: ordenarlas, ver su paso y rellenar los huecos con NaN.

Admite varias series: una por columna, una por cada valor de una columna que las distingue, o las
dos cosas. Los modelos reciben cada una por separado.
"""
from dataclasses import dataclass, field

import numpy as np

from Orange.data import TimeVariable

from .core.adapters.base import ModelError
from .core.models import Series
from .i18n import LocalizedMessage

DAY = 86400.
MIN_STEPS = 3
MIN_WORKDAYS = 8               # valores en dos semanas laborables, por si hay festivos
MAX_GRID = 20                  # si al rellenar huecos saldría 20 veces más larga, no es un paso
_PERIODS = {"month": (12,), "quarter": (4,), "year": (1,), "day": (7,), "hour": (24, 168),
            "minute": (60, 1440), "week": (52,), "workday": (5,)}


@dataclass(frozen=True)
class Step:
    """Cada cuánto hay un valor: ``size`` segundos, meses, o filas si no hay tiempo. En los días
    laborables (de lunes a viernes) ``size`` es un día."""
    kind: str                     # "seconds", "months", "workdays" o "rows"
    size: float
    day: int = 31                 # meses: el día, según toda la serie; si un mes no llega, su último

    def after(self, last, n):
        """Los ``n`` instantes que siguen a ``last``."""
        ahead = np.arange(1, n + 1)
        if self.kind == "months":
            months = _to_months(np.array([last]))[0] + int(self.size) * ahead
            start = months.astype("datetime64[M]").astype("datetime64[D]").astype(np.int64)
            days = start + np.minimum(self.day, _month_length(months)) - 1
        elif self.kind == "workdays":
            days = np.busday_offset(_to_days(last).astype("datetime64[D]"), ahead).astype(np.int64)
        else:
            return last + self.size * ahead
        return days * DAY + last % DAY

    def places(self, t):
        """Cuántos pasos hay desde el primero de unos instantes hasta cada uno."""
        if self.kind == "months":
            months = _to_months(t)
            return (months - months[0]) // int(self.size)
        if self.kind == "workdays":
            days = _to_days(t).astype("datetime64[D]")
            return np.busday_count(days[0], days)
        return np.round((t - t[0]) / self.size).astype(int)

    @property
    def periods(self):
        """Pasos de los ciclos que cabe esperar con este paso (7 días, 12 meses…)."""
        name = {("months", 1): "month", ("months", 3): "quarter", ("months", 12): "year",
                ("seconds", DAY): "day", ("seconds", 3600.): "hour", ("seconds", 60.): "minute",
                ("seconds", 7 * DAY): "week", ("workdays", DAY): "workday"}.get(
                    (self.kind, self.size))
        return _PERIODS.get(name, ())


def _to_months(t):
    return t.astype("datetime64[s]").astype("datetime64[M]").astype(int)


def _to_days(t):
    return np.floor(np.asarray(t) / DAY).astype(np.int64)


def _month_length(months):
    start = np.asarray(months).astype("datetime64[M]")
    return ((start + 1).astype("datetime64[D]") - start.astype("datetime64[D]")).astype(int)


def _day_of_month(t):
    """El día del mes en que cae toda la serie (31 si siempre es el último), o ``None``.

    Hace falta verla entera: un 28 de febrero suelto puede ser «el día 28» o «fin de mes».
    """
    months = _to_months(t)
    length = _month_length(months)
    day = _to_days(t) - months.astype("datetime64[M]").astype("datetime64[D]").astype(np.int64) + 1
    usual = 31 if (day == length).all() else int(day.max())
    return usual if (day == np.minimum(usual, length)).all() else None


def _only_workdays(t):
    """Si unos instantes diarios se saltan los fines de semana, y hay dos semanas para saberlo."""
    days = _to_days(t)
    if len(t) < MIN_WORKDAYS or (t % DAY != t[0] % DAY).any() or ((days + 3) % 7 > 4).any():
        return False                              # el día 0 fue jueves
    first, last = days[[0, -1]].astype("datetime64[D]")
    return np.busday_count(first, last) + 1 >= 10


def find_step(t):
    """``Step`` de unos instantes ya ordenados y sin repetir, o ``None`` si no son regulares."""
    if len(t) < 2:
        return None
    gaps = np.diff(t)
    small = float(np.min(gaps))
    dates = abs(t).max() < 1e11
    if dates and (t == np.round(t)).all() and small >= 28 * DAY:
        months, day = _to_months(t), _day_of_month(t)
        d = np.diff(months)
        if day is not None and (d > 0).all():
            size = int(np.gcd.reduce(d))
            if (months[-1] - months[0]) / size < MAX_GRID * len(t) + 1:
                return Step("months", size, day)
    # el paso es el hueco más corto, si todos los demás son múltiplos suyos
    ratio = gaps / small
    if (abs(ratio - np.round(ratio)) < .02 * np.maximum(1, ratio) ** .5).all() \
            and ratio.sum() < MAX_GRID * len(t) + 1:
        size = float((t[-1] - t[0]) / np.round(ratio).sum())
        size = round(size) if abs(size - round(size)) < 1e-6 * size else size
        if dates and size == DAY and _only_workdays(t):
            return Step("workdays", DAY)
        return Step("seconds", size)
    return None


@dataclass
class One:
    """Una serie ya puesta en orden, con un valor (o NaN) en cada paso."""
    name: str
    target: str                   # columna de la que sale
    group: str                    # valor que la distingue, o ""
    times: np.ndarray             # instantes, o números de fila
    values: np.ndarray
    step: Step
    past: dict = field(default_factory=dict)      # covariables: nombre -> valores

    def cut(self, n):
        """La serie sin sus últimos ``n`` pasos."""
        return One(self.name, self.target, self.group, self.times[:-n], self.values[:-n],
                   self.step, {k: v[:-n] for k, v in self.past.items()})


@dataclass
class Many:
    """Lo que se lee de una tabla, con lo que haya que contar al usuario."""
    series: list
    time: object                  # variable temporal, o ``None``
    notes: list = field(default_factory=list)


def time_variable(data):
    """La columna de tiempo de una tabla: la de Timeseries o la primera que lo sea."""
    found = getattr(data, "time_variable", None)
    if found is not None and any(v == found for v in data.domain.variables + data.domain.metas):
        return found
    return next((v for v in data.domain.variables + data.domain.metas
                 if isinstance(v, TimeVariable)), None)


def numeric(domain, but=()):
    """Columnas que pueden ser una serie: numéricas que no son el tiempo. El objetivo, primero."""
    return [v for v in domain.class_vars + domain.attributes + domain.metas
            if v.is_continuous and not isinstance(v, TimeVariable) and v not in but]


def _covariates(data, variables):
    """``{nombre: valores}``: una categoría de más de dos valores ocupa una columna por valor."""
    out = {}
    for v in variables:
        x = data.get_column(v).astype(float)
        if v.is_discrete and len(v.values) > 2:
            for i, label in enumerate(v.values):
                out["%s=%s" % (v.name, label)] = np.where(np.isnan(x), np.nan, x == i)
        else:
            out[v.name] = x
    return out


def _missing(text):
    """Si un valor de una columna de texto es «no se sabe»: vacío, «?», ``None`` o NaN."""
    return text is None or text != text or str(text).strip() in ("", "?")


def codes(data, var):
    """``(etiquetas, número de la de cada fila)``: NaN en las filas sin valor."""
    column = data.get_column(var)
    if var.is_discrete:
        return list(var.values), column.astype(float)
    out = np.full(len(data), np.nan)
    known = np.array([not _missing(v) for v in column], dtype=bool)
    names, out[known] = np.unique(np.array([str(v) for v in column[known]], dtype=object),
                                  return_inverse=True)
    return list(names), out


def _groups(data, var):
    """``([(etiqueta, filas)], filas sin etiqueta)``."""
    if var is None:
        return [("", np.arange(len(data)))], 0
    names, code = codes(data, var)
    parts = [(name, np.flatnonzero(code == i)) for i, name in enumerate(names)]
    return [(name, rows) for name, rows in parts if len(rows)], int(np.isnan(code).sum())


def read(data, targets, time=None, group=None, covariates=()):
    """``Many`` con una serie por cada columna de ``targets`` y cada valor de ``group``."""
    if not targets:
        raise ModelError("Choose at least one column to forecast.")
    many, extra = Many([], time), _covariates(data, covariates)
    columns = {v.name: data.get_column(v).astype(float) for v in targets}
    clock = data.get_column(time).astype(float) if time is not None else None
    unsorted = repeated = irregular = lost = filled = 0
    parts, nameless = _groups(data, group)
    for label, rows in parts:
        step = Step("rows", 1.)
        t = np.arange(1, len(rows) + 1, dtype=float)
        if clock is not None:
            known = ~np.isnan(clock[rows])
            lost += int((~known).sum())
            rows = rows[known]
            t = clock[rows]
            if (np.diff(t) < 0).any():
                unsorted += 1
            order = np.argsort(t, kind="stable")
            rows, t = rows[order], t[order]
            keep = np.append(np.diff(t) > 0, True)      # de cada instante repetido, el último
            if len(t) and not keep.all():
                repeated += int((~keep).sum())
                rows, t = rows[keep], t[keep]
            if len(t) >= 2:
                step = find_step(t)
                if step is None:
                    irregular += 1
                    step = Step("seconds", float(np.median(np.diff(t))))
                    grid = np.arange(len(t))
                else:
                    grid = step.places(t)
            else:
                grid = np.arange(len(t))
        else:
            grid = np.arange(len(t))
        n = int(grid[-1]) + 1 if len(grid) else 0
        filled += n - len(grid)
        if n > len(grid):
            full = np.concatenate([t[:1], step.after(t[0], n - 1)])
            full[grid] = t
            t = full

        def spread(x):
            out = np.full(n, np.nan)
            out[grid] = x[rows]
            return out
        past = {k: spread(x) for k, x in extra.items()}
        for v in targets:
            y = spread(columns[v.name])
            ok = np.flatnonzero(np.isfinite(y))
            # lo que falta al final es lo que se quiere pronosticar, y al principio no dice nada
            first, last = (ok[0], ok[-1] + 1) if len(ok) else (0, 0)
            name = " · ".join(p for p in ((v.name if len(targets) > 1 or not label else ""), label)
                              if p)
            many.series.append(One(name, v.name, label, t[first:last], y[first:last], step,
                                   {k: x[first:last] for k, x in past.items()}))
    short = [s for s in many.series if np.isfinite(s.values).sum() < MIN_STEPS]
    if short:
        many.series = [s for s in many.series if np.isfinite(s.values).sum() >= MIN_STEPS]
        if not many.series:
            raise ModelError("The series are too short: at least {} values are needed.", MIN_STEPS)
        many.notes.append(LocalizedMessage(
            "{} series have fewer than {} values and are left out: {}", len(short), MIN_STEPS,
            _some([s.name for s in short])))
    if not many.series:
        raise ModelError("There are no series.")
    if nameless:
        many.notes.append(LocalizedMessage("{} rows without a value in {} are not used.", nameless,
                                           group.name))
    for n, text in ((unsorted, "The rows were not in order of time: they have been sorted."),
                    (repeated, "{} rows repeat a moment of time: the last one of each is used."),
                    (lost, "{} rows without a time are not used."),
                    (filled, "{} steps are missing in the data: the model sees them as gaps."),
                    (irregular, "The times are not evenly spaced: the model takes the values as "
                                "if they were.")):
        if n:
            many.notes.append(LocalizedMessage(text, *([n] if "{}" in text else [])))
    return many


def _some(names, limit=3):
    return ", ".join(names[:limit]) + ("…" if len(names) > limit else "")


def future_covariates(many, horizon, table, covariates, time, group):
    """``([{nombre: valores} por serie], avisos)`` de lo que se sabe del futuro.

    Las filas se casan por el instante (y por la serie), nunca por el orden. Una covariable a la
    que le falte algún valor en el horizonte de alguna serie no se usa como conocida: solo su
    pasado.
    """
    if table is None or not covariates:
        return [{} for _ in many.series], []
    same = {v.name: v for v in table.domain.variables + table.domain.metas}
    notes, usable = [], []
    for v in covariates:
        w = same.get(v.name)
        if w is None or w.is_discrete != v.is_discrete or w.is_string:
            continue
        if v.is_discrete and w.values != v.values:
            w = None if not set(w.values) <= set(v.values) else w
        if w is not None:
            usable.append((v, w))
    if not usable:
        notes.append(LocalizedMessage("The future covariates have none of the chosen columns."))
        return [{} for _ in many.series], notes
    clock = same.get(time.name) if time is not None else None
    if time is not None and clock is None:
        notes.append(LocalizedMessage("The future covariates have no column {}: their rows cannot "
                                      "be matched.", time.name))
        return [{} for _ in many.series], notes
    parts = dict(_groups(table, same[group.name])[0]) \
        if group is not None and group.name in same else {None: np.arange(len(table))}
    columns = {}
    for v, w in usable:
        x = table.get_column(w).astype(float)
        if v.is_discrete:
            to = np.array([v.values.index(k) for k in w.values] + [0], dtype=float)
            x = np.where(np.isnan(x), np.nan, to[np.nan_to_num(x).astype(int)])
            if len(v.values) > 2:
                for i, label in enumerate(v.values):
                    columns["%s=%s" % (v.name, label)] = (
                        v.name, np.where(np.isnan(x), np.nan, x == i))
                continue
        columns[v.name] = (v.name, x)
    t = table.get_column(clock).astype(float) if clock is not None else None
    found, missing = [], {}
    for s in many.series:
        rows = parts.get(s.group, parts.get(None, np.empty(0, dtype=int)))
        out = {}
        if t is None:
            place = [rows[i] if i < len(rows) else -1 for i in range(horizon)]
        else:
            moments = s.step.after(s.times[-1], horizon)
            slack = .01 * max(moments[0] - s.times[-1], 1e-9)
            order = rows[np.argsort(t[rows], kind="stable")] if len(rows) else rows
            order = order[~np.isnan(t[order])]
            at = np.searchsorted(t[order], moments - slack)
            place = [order[a] if a < len(order) and abs(t[order[a]] - m) <= slack else -1
                     for a, m in zip(at, moments)]
        place = np.array(place, dtype=int)
        for name, (origin, x) in columns.items():
            values = np.where(place >= 0, x[place], np.nan) if len(x) else np.full(horizon, np.nan)
            gone = int(np.isnan(values).sum())
            if gone:
                missing[origin] = max(missing.get(origin, 0), gone)
            out[name] = values
        found.append(out)
    for origin, gone in missing.items():
        notes.append(LocalizedMessage("{} is missing in {} of the {} steps ahead: only its past "
                                      "is used.", origin, gone, horizon))
    bad = {n for n, (origin, _) in columns.items() if origin in missing}
    return [{n: v for n, v in f.items() if n not in bad} for f in found], notes


def period(s):
    """Pasos del ciclo más claro de una serie, o 1: la referencia que repite el último ciclo."""
    y = s.values[-2000:]
    ok = np.isfinite(y)
    if ok.sum() < 8:
        return 1
    y = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
    y = np.diff(y)
    y = y - y.mean()
    power = float(y @ y)
    if power <= 1e-12:
        return 1
    best, score = 1, .3
    options = [p for p in s.step.periods if p > 1] or range(2, min(len(y) // 2, 400) + 1)
    for p in options:
        if 2 * p < len(y):
            r = float(y[p:] @ y[:-p]) / power
            if r > score + 1e-3:
                best, score = p, r
    return best


def longest_cycle(data, time):
    """Pasos del ciclo más largo que cabe esperar por el calendario de una tabla, o 1. Sin leerla."""
    if time is None:
        return 1
    t = np.unique(np.asarray(data[:100000].get_column(time), dtype=float))
    step = find_step(t[np.isfinite(t)])
    return max(step.periods, default=1) if step else 1


def repeat_last(s, horizon, cycle=1):
    """La referencia: repetir el último ciclo (o el último valor)."""
    y = s.values
    ok = np.flatnonzero(np.isfinite(y))
    y = np.interp(np.arange(len(y)), ok, y[ok])
    return np.resize(y[-cycle:], horizon)


def request(series, future=None):
    """Lo que se pide al motor. Una covariable sin ningún dato en alguna serie no se manda."""
    future = future or [{} for _ in series]
    names = [k for k in series[0].past if all(np.isfinite(s.past[k]).any() for s in series)]
    ahead = [k for k in names if all(k in f for f in future)]
    return [Series(s.values, {k: s.past[k] for k in names}, {k: f[k] for k in ahead})
            for s, f in zip(series, future)]
