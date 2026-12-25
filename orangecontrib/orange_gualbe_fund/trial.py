# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Probar un modelo con los datos del usuario, siempre junto a una referencia sencilla.

Cada fila se predice sin que el modelo la haya visto, y las referencias, con las mismas partes.
"""
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import images, known, runtime, series
from .core.adapters.base import _LIMITS, _ROWS, ModelError
from .core.cancel import check
from .core.catalog import CLASSIFICATION, FORECAST, IMAGE, REGRESSION, SERIES, TABLE
from .i18n import LocalizedMessage, tr
from .learner import Head, _known, dense, task_of

FOLDS = 5
SAMPLE = 2000                  # filas como mucho en la prueba rápida
MIN_ROWS = 10
# cómo se llama cada medida, y si es mejor que sea más alta
METRICS = {"accuracy": ("Accuracy", True), "logloss": ("Log loss", False),
           "rmse": ("RMSE", False), "r2": ("R²", True), "mase": ("Relative error (MASE)", False),
           "mae": ("Mean error (MAE)", False)}
MAIN = {CLASSIFICATION: "accuracy", REGRESSION: "rmse", FORECAST: "mase"}


@dataclass(frozen=True)
class Score:
    name: object                  # texto, o ``LocalizedMessage`` si es una referencia
    values: dict                  # medida -> valor
    seconds: float = None
    reference: bool = False
    failure: object = None        # por qué no hay valores


@dataclass
class Trial:
    ref: object
    task: str
    scores: list                  # el modelo, y después las referencias
    rows: int                     # filas (o series) con las que se ha probado
    total: int
    how: object                   # cómo se ha probado
    warnings: list = field(default_factory=list)
    device: str = ""
    values: np.ndarray = None     # predicción de cada fila, sin haberla visto
    proba: np.ndarray = None
    detail: dict = field(default_factory=dict)
    coverage: tuple = None        # (intervalo en %, parte de lo escondido que cae dentro)
    seen: object = None           # aviso si el modelo ya había aprendido de estas filas

    @property
    def main(self):
        return MAIN[self.task]

    def beats_references(self):
        """Si mejora a todas las referencias en la medida principal; ``None`` si no se sabe."""
        if self.seen is not None:
            return None
        up = METRICS[self.main][1]
        mine = self.scores[0].values.get(self.main)
        rest = [s.values[self.main] for s in self.scores[1:] if self.main in s.values]
        if mine is None or not rest:
            return None
        return all(mine > v if up else mine < v for v in rest)


def quality(task, y, value, proba=None):
    """Las medidas de unas predicciones."""
    if task == CLASSIFICATION:
        out = {"accuracy": float(np.mean(value == y))}
        if proba is not None:
            p = proba[np.arange(len(y)), y.astype(int)]
            out["logloss"] = float(-np.mean(np.log(np.clip(p, 1e-15, 1))))
        return out
    wrong = float(np.mean((value - y) ** 2))
    spread = float(np.var(y))
    out = {"rmse": wrong ** .5}
    if spread > 0:
        out["r2"] = 1 - wrong / spread
    return out


def admits(ref, data):
    """Si un modelo sirve para unos datos: ``None``, o el mensaje de por qué no."""
    from .learner import FoundationLearner
    if data is None:
        return None
    if ref.data == SERIES:
        if not series.numeric(data.domain):
            return LocalizedMessage("The data has no numeric column to forecast.")
        if len(data) < 2 * series.MIN_STEPS:
            return LocalizedMessage("The series are too short: at least {} values are needed.",
                                    2 * series.MIN_STEPS)
        if data.domain.class_var is not None and series.time_variable(data) is None:
            return LocalizedMessage("The data has a target and no column of time: it is a table, "
                                    "not a series.")
        return None
    problem = FoundationLearner(ref).problem(data.domain)
    if problem is None and ref.data == IMAGE and images.find_variable(data) is None:
        problem = ModelError("The data has no column with images.")
    if problem is not None:
        return problem.message
    if int((~np.isnan(data.Y.astype(float).ravel())).sum()) < 2:
        return LocalizedMessage("The model needs at least two rows with a known target.")
    return None


def kind_of(data):
    """Qué tipo de datos parece una tabla, para proponer primero sus modelos."""
    if images.find_variable(data) is not None and not data.domain.attributes:
        return IMAGE
    if data.domain.class_var is None and series.time_variable(data) is not None:
        return SERIES
    if data.domain.class_var is None and images.find_variable(data) is not None:
        return IMAGE
    if hasattr(data, "time_variable") and series.time_variable(data) is not None:
        return SERIES
    return TABLE


def advice(limits, ref, data):
    """Avisos de tamaño de unos datos para un modelo, antes de calcular nada."""
    out = []
    if ref.data != TABLE or data is None:
        return out
    n, cv = len(data), data.domain.class_var
    have = {"rows": n, "columns": len(data.domain.attributes),
            "classes": len(cv.values) if cv is not None and cv.is_discrete else None}
    for key, (what, text) in _LIMITS.items():
        if limits.get(key) is not None and have.get(what) is not None \
                and have[what] > limits[key]:
            out.append(LocalizedMessage(text, limits[key], have[what]))
    if n < limits.get("min_rows", 0):
        out.append(LocalizedMessage(_ROWS, limits["min_rows"], n))
    return out


# -- tablas e imágenes ---------------------------------------------------------------------------

def folds(y, discrete, n=FOLDS, seed=0):
    """``[(aprender, predecir)]``. Con clases, cada parte lleva la misma proporción de cada una."""
    from sklearn.model_selection import KFold, StratifiedKFold
    n = min(n, len(y))
    if discrete and np.bincount(y.astype(int)).max() >= n:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")              # clases con menos filas que partes
            return list(StratifiedKFold(n, shuffle=True, random_state=seed).split(y, y))
    return list(KFold(n, shuffle=True, random_state=seed).split(y))


def sample(y, discrete, limit, seed=0):
    """Hasta ``limit`` filas al azar, con las clases en la misma proporción."""
    if limit is None or len(y) <= limit:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    if not discrete:
        return np.sort(rng.choice(len(y), limit, replace=False))
    order = rng.permutation(len(y))
    order = order[np.argsort(y[order], kind="stable")]
    return np.sort(order[np.linspace(0, len(y) - 1, limit).astype(int)])


def _simple(x, categorical, n):
    """La referencia lineal, con lo que necesita para tragar los mismos datos."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    rest = [i for i in range(x.shape[1]) if i not in set(categorical)]
    parts = []
    if rest:
        parts.append(("n", make_pipeline(SimpleImputer(keep_empty_features=True),
                                         StandardScaler()), rest))
    if categorical:
        parts.append(("c", make_pipeline(
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", max_categories=50)), list(categorical)))
    return make_pipeline(ColumnTransformer(parts),
                         LogisticRegression(max_iter=500) if n else
                         RidgeCV(np.logspace(-3, 3, 13)))


def _predict_simple(x, y, new, categorical, n):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = _simple(x, categorical, n).fit(x, y.astype(int) if n else y)
        if not n:
            return est.predict(new), None
        out = np.zeros((len(new), n))
        out[:, est.classes_] = est.predict_proba(new)
    return out.argmax(axis=1).astype(float), out


def _predict_nothing(y, m, n):
    """Lo que acertaría quien no mira los datos: siempre la clase más frecuente, o la media."""
    if not n:
        return np.full(m, y.mean()), None
    share = np.bincount(y.astype(int), minlength=n) / len(y)
    return np.full(m, float(share.argmax())), np.tile(share, (m, 1))


def supervised(ref, data, device="auto", limit=SAMPLE, image_column="", progress=None,
               should_stop=None):
    """``Trial`` de un modelo de tablas o de imágenes, por validación cruzada."""
    from .learner import FoundationLearner
    problem = FoundationLearner(ref).problem(data.domain)
    if problem is not None:
        raise problem
    data = _known(data)
    y_all, cv = data.Y.astype(float).ravel(), data.domain.class_var
    n, task = len(cv.values) if cv.is_discrete else 0, task_of(data.domain)
    if len(data) < MIN_ROWS:
        raise ModelError("To try a model, at least {} rows with a known target are needed.",
                         MIN_ROWS)
    chosen = sample(y_all, bool(n), limit)
    part, y = data[chosen], y_all[chosen]
    if n and len(np.unique(y)) < 2:
        raise ModelError("All the rows are of the same class: there is nothing to tell apart.")
    notes, categorical, bad = [], [], []
    with runtime.listening(None, should_stop) as heard:
        started = time.monotonic()
        if ref.data == IMAGE:
            var = images.find_variable(part, image_column)
            if var is None:
                raise ModelError("The data has no column with images.")
            files = images.paths(part, var)
            heard.progress = lambda stage, done, total: progress and progress(
                stage, .8 * done / max(total, 1), 1)
            x, bad = images.embed(ref, files, device)
            if bad:
                notes.append(LocalizedMessage("{} images cannot be used and are left out: {}.",
                                              len(bad), images.explain(files, bad)))
                ok = np.ones(len(x), dtype=bool)
                ok[[i for i, _ in bad]] = False
                x, y, chosen = x[ok], y[ok], chosen[ok]
                if len(y) < MIN_ROWS:
                    raise ModelError("To try a model, at least {} rows with a known target are "
                                     "needed.", MIN_ROWS)
        else:
            x = dense(part.X)
            categorical = [i for i, a in enumerate(data.domain.attributes) if a.is_discrete]
        spent = time.monotonic() - started
        parts, limits = folds(y, bool(n)), models_limits(ref)
        value, proba = np.full(len(y), np.nan), np.full((len(y), n), np.nan) if n else None
        simple = [np.full(len(y), np.nan), np.full((len(y), n), np.nan) if n else None]
        lazy = [np.full(len(y), np.nan), np.full((len(y), n), np.nan) if n else None]
        device_used, linear_failure = "", None
        for k, (a, b) in enumerate(parts):
            check(should_stop)
            heard.progress = lambda stage, done, total, k=k: progress and progress(
                stage, k + done / max(total, 1), len(parts))
            t = time.monotonic()
            if ref.data == IMAGE:
                got = Head.fit(x[a], y[a], n).predict(x[b])
                value[b] = got[0] if n else got
                if n:
                    proba[b] = got[1]
            else:
                answer = runtime.models().predict_table(
                    ref.version, x[a], y[a], x[b], task, classes=n or None,
                    categorical=categorical, device=device, **runtime.hooks())
                runtime.tell(answer.warnings)
                device_used = answer.device
                if n:
                    proba[b] = answer.arrays["proba"]
                    value[b] = proba[b].argmax(axis=1)
                else:
                    value[b] = answer.arrays["prediction"]
            spent += time.monotonic() - t
            nothing = _predict_nothing(y[a], len(b), n)
            lazy[0][b] = nothing[0]
            if n:
                lazy[1][b] = nothing[1]
            if ref.data == TABLE and linear_failure is None:
                try:
                    if n and len(np.unique(y[a])) < 2:
                        got = nothing
                    else:
                        got = _predict_simple(x[a], y[a], x[b], categorical, n)
                    simple[0][b] = got[0]
                    if n:
                        simple[1][b] = got[1]
                except (ValueError, np.linalg.LinAlgError) as e:
                    linear_failure = LocalizedMessage("The reference failed: {}", str(e)[:200])
            if progress:
                progress("Computing…", k + 1, len(parts))
    scores = [Score(ref.name, quality(task, y, value, proba), spent)]
    if ref.data == TABLE:
        name = LocalizedMessage("Logistic regression" if n else "Linear regression")
        scores.append(Score(name, {} if linear_failure else quality(task, y, *simple),
                            reference=True, failure=linear_failure))
    scores.append(Score(LocalizedMessage("Always the most frequent class" if n
                                         else "Always the mean"),
                        quality(task, y, *lazy), reference=True))
    notes += advice(limits, ref, part)
    # al probarlo aprende con menos filas de las que hay: que falten esas no es un aviso
    notes += [w for w in heard.warnings if w.key not in {x.key for x in notes}
              and not (w.key == _ROWS and len(data) >= w.fmt[0])]
    said = known.message(ref, known.of_images(ref, [f for i, f in enumerate(files) if i not in {
        j for j, _ in bad}]) if ref.data == IMAGE else known.of_table(
            ref, data.domain.attributes, x))
    out = np.full(len(data), np.nan)
    out[chosen] = value
    full = np.full((len(data), n), np.nan) if n else None
    if n:
        full[chosen] = proba
    return Trial(ref, task, scores, len(y), len(data), LocalizedMessage(
        "Each row is predicted by a model that has not seen it ({} parts).", len(parts)),
        notes + ([said] if said is not None else []), device_used, out, full, seen=said)


def models_limits(ref):
    models = runtime.models()
    try:
        return models.limits(models.store.get(ref.version))
    except Exception:  # pylint: disable=broad-except
        return {}


# -- series --------------------------------------------------------------------------------------

def forecast(ref, many, horizon=None, device="auto", limit=20, progress=None, should_stop=None,
             confidence=80):
    """``Trial`` de un modelo de series: esconde el final de cada una y lo pronostica.

    ``detail`` lleva ``{nombre de la serie: (instantes, pronóstico, bajo, alto)}``.
    """
    from .forecaster import levels
    usable = [s for s in many.series if len(s.values) >= 2 * series.MIN_STEPS]
    if not usable:
        raise ModelError("The series are too short to hide their end and try the model.")
    total, usable = len(usable), usable[:limit]
    shortest = min(len(s.values) for s in usable)
    h = min(horizon or 24, max(1, shortest // 4), 512)
    cut = [s.cut(h) for s in usable]
    pairs = [(s, c) for s, c in zip(usable, cut)
             if np.isfinite(c.values).sum() >= series.MIN_STEPS
             and np.isfinite(s.values[-h:]).any()]
    if not pairs:
        raise ModelError("The series are too short to hide their end and try the model.")
    answer = runtime.models().predict_series(
        ref.version, series.request([c for _, c in pairs]), h, quantiles=levels(confidence),
        device=device, progress=progress, should_stop=should_stop)
    guess = {ref.name: answer.arrays["prediction"],
             "last": np.array([series.repeat_last(c, h) for _, c in pairs])}
    cycles = [series.period(c) for _, c in pairs]
    if any(p > 1 for p in cycles):
        guess["cycle"] = np.array([series.repeat_last(c, h, p)
                                   for (_, c), p in zip(pairs, cycles)])
    scores = []
    for name, g in guess.items():
        relative, plain = [], []
        for (s, c), one in zip(pairs, g):
            error = float(np.nanmean(np.abs(s.values[-h:] - one)))
            jumps = np.abs(np.diff(c.values))
            scale = float(np.nanmean(jumps)) if np.isfinite(jumps).any() else 0
            plain.append(error)
            if scale > 0:
                relative.append(error / scale)
        values = {"mase": float(np.mean(relative))} if relative else {}
        if len(pairs) == 1:
            values["mae"] = plain[0]
        title = {"last": LocalizedMessage("Repeat the last value"),
                 "cycle": LocalizedMessage("Repeat the last cycle")}.get(name, name)
        scores.append(Score(title, values, answer.seconds if name == ref.name else None,
                            reference=name != ref.name))
    q = np.sort(answer.arrays["quantiles"], axis=2)
    detail = {s.name: (s.times[-h:], one, a[:, 0], a[:, -1])
              for (s, _), one, a in zip(pairs, answer.arrays["prediction"], q)}
    inside = np.concatenate([(s.values[-h:] >= a[:, 0]) & (s.values[-h:] <= a[:, -1])
                             for (s, _), a in zip(pairs, q)])
    there = np.concatenate([np.isfinite(s.values[-h:]) for s, _ in pairs])
    coverage = confidence, float(inside[there].mean())
    said = known.message(ref, known.of_series(ref, [
        (s.values, range(len(s.values) - h, len(s.values))) for s, _ in pairs]), True)
    return Trial(ref, FORECAST, scores, len(pairs), total, LocalizedMessage(
        "The last {} steps of each series are hidden and then forecast.", h),
        list(many.notes) + list(answer.warnings) + ([said] if said is not None else []),
        answer.device, detail=detail, coverage=coverage, seen=said)


def run(ref, data, device="auto", progress=None, should_stop=None):
    """La prueba rápida de Model Explorer, con las columnas que parezcan las adecuadas."""
    if ref.data != SERIES:
        return supervised(ref, data, device, progress=progress, should_stop=should_stop)
    problem = admits(ref, data)
    if problem is not None:
        raise ModelError(problem.key, *problem.fmt)
    first = series.numeric(data.domain)
    first = [v for v in first if v in data.domain.class_vars] or first
    many = series.read(data, first[:20], series.time_variable(data))
    return forecast(ref, many, device=device, progress=progress, should_stop=should_stop)


def title(score):
    return score.name.text() if isinstance(score.name, LocalizedMessage) else str(score.name)


def metric_title(key):
    return tr(METRICS[key][0])
