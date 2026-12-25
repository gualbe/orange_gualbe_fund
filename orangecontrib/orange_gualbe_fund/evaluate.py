# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Evaluar modelos fundacionales con los datos del usuario, siempre junto a sus referencias.

1. ``Plan.make`` decide los cortes **antes** de calcular nada: qué filas (o qué tramo de cada serie)
   se aprenden y cuáles se predicen. Son los mismos para todos.
2. ``Evaluation.run`` hace una celda por modelo y corte. Cada una se queda guardada: parar conserva
   lo hecho, y seguir, o añadir otro modelo, no lo repite.
3. ``Evaluation.outcome`` resume las celdas acabadas. Un modelo que falla sale aparte, con su causa,
   y no entra en las medias.
4. ``Evaluation.report`` es lo que se anota en la versión, y ``repeat`` lo vuelve a calcular.

Todo lo que se aprende de los datos (medias, escalas, categorías, el ciclo de una serie) sale solo
de la parte de aprender de cada corte.
"""
import hashlib
import importlib.metadata
import platform
import time
import warnings
from dataclasses import dataclass, field, replace

import numpy as np

from . import images, known, references, runtime, scores, series, trial
from .core import evaluations
from .core.adapters.base import ModelError
from .core.cancel import Cancelled, check
from .core.catalog import CLASSIFICATION, FORECAST, IMAGE, REGRESSION, SERIES, TABLE
from .core.files import fingerprint
from .core.seen import NO, Seen
from .i18n import LocalizedError, LocalizedMessage
from .learner import FoundationLearner, Head, dense, task_of
from .references import Guess

PIXELS = 8                     # lado de la imagen reducida que ven las referencias
PROBE = 32                     # imágenes con las que se mide cuánto tarda cada una
MIN_PAST = 2 * series.MIN_STEPS


@dataclass(frozen=True)
class Setup:
    """Lo que elige el usuario. Las columnas van por su nombre; al guardarlo, por su posición."""
    folds: int = 5
    repeats: int = 2
    seed: int = 0
    rows: int = None              # con cuántas filas, si no son todas
    group: str = ""               # las filas con el mismo valor no se reparten entre dos partes
    image: str = ""
    horizon: int = 12
    origins: int = 3
    targets: tuple = ()
    time: str = ""
    by: str = ""                  # columna que distingue las series
    device: str = "auto"


# -- cortes ---------------------------------------------------------------------------------------
# Con ``RandomState``, cuya secuencia numpy promete no cambiar: si no, una evaluación guardada no se
# podría repetir en otra versión de Orange.

def pick(y, discrete, limit, seed=0):
    """Hasta ``limit`` filas al azar, con las clases en la misma proporción."""
    if limit is None or len(y) <= limit:
        return np.arange(len(y))
    order = np.random.RandomState([seed, 7]).permutation(len(y))
    if not discrete:
        return np.sort(order[:limit])
    order = order[np.argsort(y[order], kind="stable")]
    return np.sort(order[np.linspace(0, len(y) - 1, limit).astype(int)])


def _parts(y, discrete, group, k, random):
    """A qué parte va cada fila."""
    n = len(y)
    if group is None:
        order = random.permutation(n)
        if discrete:                              # cada clase, repartida por igual
            order = order[np.argsort(y[order], kind="stable")]
        out = np.empty(n, dtype=int)
        out[order] = np.arange(n) % k
        return out
    _, group = np.unique(group, return_inverse=True)
    label = y.astype(int) if discrete else np.zeros(n, dtype=int)
    counts = np.zeros((group.max() + 1, label.max() + 1))
    np.add.at(counts, (group, label), 1)
    share = counts / np.maximum(counts.sum(axis=0), 1)
    order = random.permutation(len(counts))
    order = order[np.argsort(-counts[order].sum(axis=1), kind="stable")]
    filled, where = np.zeros((k, counts.shape[1])), np.empty(len(counts), dtype=int)
    for g in order:                               # de mayor a menor, donde menos desequilibre
        where[g] = ((filled + share[g]) ** 2 - filled ** 2).sum(axis=1).argmin()
        filled[where[g]] += share[g]
    return where[group]


def make_cuts(y, discrete, group=None, folds=5, repeats=2, seed=0):
    """``[(aprender, predecir)]``, con todas las filas predichas una vez en cada repetición."""
    out = []
    for r in range(repeats):
        part = _parts(y, discrete, group, folds, np.random.RandomState([seed, r]))
        out += [(np.flatnonzero(part != f), np.flatnonzero(part == f)) for f in range(folds)]
    return [(a, b) for a, b in out if len(a) and len(b)]


def _plain(x):
    """Una sola forma de escribir el cero y lo que falta, para que la huella no dependa de ella."""
    x = np.array(x, dtype=np.float64)
    x[np.isnan(x)] = np.nan
    return x + 0.


class TooFewRows(ModelError):
    """Menos filas de las que hacen falta para repartirlas."""


@dataclass
class Plan:
    """Qué se va a medir y con qué cortes."""
    kind: str                     # table, image o series
    task: str
    data: object                  # la tabla, para la salida de Orange
    setup: Setup
    classes: int = 0
    rows: np.ndarray = None       # fila de la tabla de la que sale cada una
    x: np.ndarray = None          # columnas; en imágenes, píxeles reducidos para las referencias
    y: np.ndarray = None
    categorical: list = field(default_factory=list)
    attributes: list = field(default_factory=list)   # de qué variable sale cada columna de ``x``
    files: list = None
    cuts: list = field(default_factory=list)     # (aprender, predecir), o [(serie, hasta dónde)]
    series: list = None
    total: int = 0                # filas (o series) que hay
    notes: list = field(default_factory=list)
    data_print: str = ""
    cuts_print: str = ""

    @property
    def size(self):
        """Filas, o series, con las que se mide."""
        return len({i for c in self.cuts for i, _ in c}) if self.kind == SERIES else len(self.y)

    @property
    def predicted(self):
        """Valores que se predicen en total, contando todos los cortes."""
        return sum(len(c) * self.setup.horizon if self.kind == SERIES else len(c[1])
                   for c in self.cuts)

    @classmethod
    def make(cls, kind, data, setup, progress=None, should_stop=None):
        if kind == SERIES:
            return cls._series(data, setup)
        return cls._rows(kind, data, setup, progress, should_stop)

    # -- tablas e imágenes ---------------------------------------------------------------

    @classmethod
    def _rows(cls, kind, data, setup, progress, should_stop):
        domain = data.domain
        if domain.class_var is None:
            raise ModelError("The data has several targets: choose one with Select Columns."
                             if domain.class_vars else
                             "The data has no target: choose one with Select Columns.")
        n = len(domain.class_var.values) if domain.class_var.is_discrete else 0
        target, notes = data.Y.astype(float).ravel(), []
        rows = np.flatnonzero(~np.isnan(target))
        if len(rows) < len(data):
            notes.append(LocalizedMessage("{} rows without a target are not used.",
                                          len(data) - len(rows)))
        group, by = None, _variable(data, setup.group)
        if by is not None:
            _, group = series.codes(data, by) if not by.is_continuous else (
                None, data.get_column(by).astype(float))
            known = ~np.isnan(group[rows])
            if not known.all():
                notes.append(LocalizedMessage("{} rows without a value in {} are not used.",
                                              int((~known).sum()), by.name))
                rows = rows[known]
            group = group[rows]
        plan = cls(kind, task_of(domain), data, setup, n, rows, total=len(data), notes=notes)
        prints = [np.array([n]), _plain(target[rows]), _plain([] if group is None else group)]
        if kind == IMAGE:
            keep, digests = plan._images(setup, progress, should_stop)
            prints[1:] = [p[keep] if len(p) else p for p in prints[1:]] + [digests]
            rows, group = rows[keep], None if group is None else group[keep]
        else:
            used = [i for i, a in enumerate(domain.attributes) if a is not by]
            if not used:
                raise ModelError("The data has no features.")
            plan.x = dense(data.X[rows])[:, used]
            plan.attributes = [domain.attributes[i] for i in used]
            plan.categorical = [j for j, i in enumerate(used) if domain.attributes[i].is_discrete]
            prints += [_plain(plan.x), np.array(plan.categorical, dtype=np.int64)]
        y = target[rows]
        plan.data_print = fingerprint(*prints)
        chosen = pick(y, bool(n), setup.rows, setup.seed)
        plan._choose(rows, y, chosen)
        group = None if group is None else group[chosen]
        plan._divide(group)
        return plan

    def _images(self, setup, progress, should_stop):
        """Lee las imágenes, reducidas. Devuelve cuáles se pueden abrir y la huella de cada una."""
        var = images.find_variable(self.data, setup.image)
        if var is None:
            raise ModelError("The data has no column with images.")
        files = images.paths(self.data[self.rows], var)
        there = [i for i, f in enumerate(files) if f is not None]
        bad = {i: LocalizedMessage("There is no image file of this computer in this row.")
               for i, f in enumerate(files) if f is None}
        pixels = np.full((len(files), 3 * PIXELS ** 2), np.nan)
        for a in range(0, len(there), images.BATCH):
            some = there[a:a + images.BATCH]
            answer = runtime.models().thumbnails(
                [files[i] for i in some], PIXELS, should_stop=should_stop,
                progress=progress and (lambda stage, done, total, a=a: progress(
                    stage, a + done, len(there))))
            pixels[some] = answer.arrays["pixels"]
            bad.update((some[i], LocalizedMessage(text, *fmt))
                       for i, text, fmt in answer.data["failures"])
        if bad:
            wrong = sorted(bad.items())
            self.notes.append(LocalizedMessage(
                "{} images cannot be used and are left out: {}.", len(bad),
                images.explain(files, wrong)))
        keep = np.array([i for i in range(len(files)) if i not in bad], dtype=int)
        digests = []
        for i in keep:
            check(should_stop)
            with open(files[i], "rb") as f:
                digests.append(hashlib.file_digest(f, "sha256").hexdigest()
                               if hasattr(hashlib, "file_digest")
                               else hashlib.sha256(f.read()).hexdigest())
        self.files, self.x = [files[i] for i in keep], pixels[keep]
        return keep, np.array(digests, dtype=object)

    def _choose(self, rows, y, chosen):
        self.rows, self.y, self.x = rows[chosen], y[chosen], self.x[chosen]
        if self.files is not None:
            self.files = [self.files[i] for i in chosen]
        if len(chosen) < len(rows):
            self.notes.append(LocalizedMessage("Measured with {} rows chosen at random out of {}.",
                                               len(chosen), len(rows)))
        if len(chosen) < trial.MIN_ROWS:
            raise TooFewRows("To evaluate a model, at least {} rows with a known target are "
                             "needed, and there are {}.", trial.MIN_ROWS, len(chosen))
        if len(np.unique(self.y)) < 2:
            raise ModelError("All the rows are of the same class: there is nothing to tell apart."
                             if self.classes else
                             "The target is the same in all the rows: there is nothing to predict.")

    def _divide(self, group):
        s, folds = self.setup, min(self.setup.folds, len(self.y))
        if group is not None:
            many = len(np.unique(group))
            if many < 2:
                raise ModelError("All the rows are of the same group: they cannot be divided.")
            if many < folds:
                self.notes.append(LocalizedMessage("There are only {} groups: the data is divided "
                                                   "into {} parts.", many, many))
            folds = min(folds, many)
        cuts = make_cuts(self.y, bool(self.classes), group, folds, s.repeats, s.seed)
        self.cuts = [(a, b) for a, b in cuts if len(np.unique(self.y[a])) > 1]
        if not self.cuts:
            raise ModelError("In every cut, the rows to learn from have the same target: choose "
                             "another way to divide the data.")
        if len(self.cuts) < len(cuts):
            self.notes.append(LocalizedMessage(
                "{} cuts are left out for everyone: all their rows to learn from have the same "
                "target.", len(cuts) - len(self.cuts)))
        if self.classes:
            unseen = sum(bool(len(np.setdiff1d(self.y[b], self.y[a]))) for a, b in self.cuts)
            if unseen:
                self.notes.append(LocalizedMessage(
                    "In {} of the {} cuts there are classes to predict that are not among the rows "
                    "to learn from: nobody can get them right there.", unseen, len(self.cuts)))
        self.cuts_print = fingerprint(self.rows.astype(np.int64), *(
            np.asarray(p, dtype=np.int64) for c in self.cuts for p in c))

    # -- series --------------------------------------------------------------------------

    @classmethod
    def _series(cls, data, setup):
        targets = [_variable(data, t) for t in setup.targets]
        if not targets or None in targets:
            raise ModelError("Choose at least one column to forecast.")
        clock, by = _variable(data, setup.time), _variable(data, setup.by)
        many = series.read(data, targets, clock, by)
        plan = cls(SERIES, FORECAST, data, setup, series=many.series, total=len(many.series),
                   notes=list(many.notes))
        plan.data_print = fingerprint(*(a for s in many.series for a in (
            _plain(s.times), _plain(s.values), np.array([s.step.kind, "%r" % s.step.size]))))
        plan._origins()
        return plan

    def _origins(self):
        h, w = self.setup.horizon, self.setup.origins
        cuts, short, flat = [[] for _ in range(w)], [], []
        for i, s in enumerate(self.series):
            room, used = 0, 0
            for j in range(w):                    # el último corte acaba donde la serie
                end = len(s.values) - (w - j) * h
                if end < max(MIN_PAST, 2) or np.isfinite(s.values[:end]).sum() < MIN_PAST:
                    continue
                room += 1
                if scores.scale(s.values[:end]) > 0 and np.isfinite(s.values[end:end + h]).any():
                    cuts[j].append((i, end))
                    used += 1
            if not used:
                (flat if room else short).append(s.name)
        self.cuts = [c for c in cuts if c]
        if not self.cuts:
            longest = max(len(s.values) for s in self.series)
            if longest - h >= MIN_PAST:
                raise ModelError("The series do not change: there is nothing to forecast.")
            raise ModelError("The series are too short to forecast {} steps: with the longest one, "
                             "up to {} can be evaluated.", h, max(longest - MIN_PAST, 0))
        for names, text in (
                (short, "{} series are too short for this horizon and are left out: {}."),
                (flat, "{} series do not change before the steps to forecast and are left out: "
                       "{}.")):
            if names:
                self.notes.append(LocalizedMessage(text, len(names), series._some(names)))
        if len(self.cuts) < w:
            self.notes.append(LocalizedMessage("There is only room for {} of the {} origins.",
                                               len(self.cuts), w))
        self.cuts_print = fingerprint(np.array([h], dtype=np.int64), *(
            np.array(c, dtype=np.int64) for c in self.cuts))

    def pasts(self, cut):
        """Las series de un corte, solo con lo que se sabía entonces."""
        out = []
        for i, end in self.cuts[cut]:
            s = self.series[i]
            out.append(s.cut(len(s.values) - end))
        return out


def _variable(data, name):
    return next((v for v in data.domain.variables + data.domain.metas if name and v.name == name),
                None)


# -- candidatos -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    """Un modelo, o una referencia (``ref`` es ``None`` y ``name``, su nombre en inglés)."""
    key: str
    name: str
    ref: object = None


@dataclass
class Row:
    """Lo que ha salido de un candidato."""
    who: Candidate
    metrics: dict = field(default_factory=dict)   # medida -> media de los cortes (o de las series)
    each: dict = field(default_factory=dict)      # medida -> valor en cada corte (o serie)
    failure: object = None        # ``LocalizedMessage``: por qué no hay medidas
    learn: float = None           # segundos por corte; ``None`` si aprende al predecir
    predict: float = None
    loading: float = 0.
    size: int = None              # bytes de sus pesos
    device: str = ""
    intervals: bool = False
    seen: Seen = Seen()           # filas de las que ya había aprendido

    @property
    def fair(self):
        return self.seen.verdict == NO


@dataclass
class Comparison:
    """``a`` frente a ``b`` en la medida elegida. ``difference.p`` ya está corregido."""
    a: str
    b: str
    difference: scores.Difference


@dataclass
class Outcome:
    task: str
    main: str
    rows: list                    # los modelos y después las referencias
    best: str                     # la mejor referencia, o ""
    comparisons: list
    done: int                     # cortes acabados por todos
    total: int
    size: int                     # filas o series
    notes: list = field(default_factory=list)
    memory: tuple = (0, 0)        # RAM y GPU del proceso motor, con todo lo cargado

    def row(self, key):
        return next((r for r in self.rows if r.who.key == key), None)

    def against(self, key):
        """La comparación de un modelo con la mejor referencia, o ``None``."""
        return next((c for c in self.comparisons if c.a == key and c.b == self.best), None)

    @property
    def leader(self):
        """El mejor de los modelos, sin contar los que ya habían visto estas filas. O ``None``."""
        found = [r for r in self.rows if r.who.ref is not None and self.main in r.metrics
                 and r.fair]
        up = scores.METRICS[self.main][1]
        return max(found, key=lambda r: r.metrics[self.main] * (1 if up else -1), default=None)


class Evaluation:
    """Una evaluación en marcha: el plan, los candidatos y lo que ya se ha calculado."""

    def __init__(self, plan, refs, only=None):
        self.plan = plan
        self.cells, self.measures, self.failures = {}, {}, {}
        self.warnings, self.memory = [], (0, 0)
        self._seen = {}
        self._shown, self._spent = {}, {}         # representación de las imágenes, y su coste
        self._walls = {}                          # lo que ha tardado cada celda, de reloj
        if plan.kind == SERIES:
            names = references.forecasting(any(
                series.period(s) > 1 for k in range(len(plan.cuts)) for s in plan.pasts(k)))
        else:
            names = references.supervised(bool(plan.classes))
        self.references = [Candidate(n, n) for n in names if only is None or n in only]
        self.use(refs)

    def use(self, refs):
        """Cambia los modelos. De los que siguen se conserva todo lo calculado."""
        self.models = [Candidate(r.version, r.name, r) for r in
                       {r.version: r for r in refs}.values()]
        keys = {c.key for c in self.candidates}
        for kept in (self.cells, self.measures):
            for k in [k for k in kept if k[0] not in keys]:
                del kept[k]
        for k in [k for k in self.failures if k not in keys]:
            del self.failures[k]

    def fork(self, refs):
        """Otra igual, con estos modelos y lo ya calculado. Al parar, el hilo que calculaba puede
        tardar en enterarse y sigue apuntando en la vieja: con la nueva se puede seguir ya."""
        out = Evaluation.__new__(Evaluation)
        out.plan, out.references = self.plan, self.references
        for name in ("cells", "measures", "failures", "_seen", "_shown", "_spent"):
            setattr(out, name, dict(getattr(self, name)))
        out._walls = {k: list(v) for k, v in list(self._walls.items())}
        out.warnings, out.memory = list(self.warnings), self.memory
        out.use(refs)
        return out

    @property
    def candidates(self):
        return self.models + self.references

    @property
    def pending(self):
        """Celdas que faltan. Las de un candidato que ha fallado no cuentan."""
        return [(c, k) for k in range(len(self.plan.cuts)) for c in self.candidates
                if c.key not in self.failures and (c.key, k) not in self.cells]

    def remaining(self):
        """Segundos que faltan, por lo que ha tardado cada uno; ``None`` si aún no se sabe."""
        left = [c.key for c, _ in self.pending]
        if any(k not in self._walls for k in left):
            return None
        return float(sum(np.median(self._walls[k]) for k in left))

    def retry(self):
        """Olvida los fallos, para volver a intentarlos."""
        self.failures.clear()

    # -- calcular ------------------------------------------------------------------------

    def run(self, progress=None, should_stop=None, on_cut=None):
        """Calcula lo que falte. ``progress(etapa, hecho, total)``; ``on_cut()`` tras cada corte."""
        left = self.pending
        total = len(left)
        with runtime.listening(None, should_stop) as heard:
            for done, (who, cut) in enumerate(left):
                if who.key in self.failures:
                    continue
                check(should_stop)
                heard.progress = lambda stage, a, b, done=done: progress and progress(
                    stage, done + min(a / b, 1) if b else done, total)
                heard.progress("Computing…", 0, 1)
                try:
                    start = time.monotonic()
                    guess = self._cell(who, cut, should_stop)
                    self._walls.setdefault(who.key, []).append(time.monotonic() - start)
                    self.measures[who.key, cut] = self._measure(guess, cut)
                    self.cells[who.key, cut] = guess
                except Cancelled:
                    raise
                except LocalizedError as e:       # del modelo, del almacén o del proceso motor
                    self.failures[who.key] = e.message
                except Exception as e:  # pylint: disable=broad-except
                    self.failures[who.key] = LocalizedMessage(
                        "The calculation failed: {}", "%s: %s" % (type(e).__name__, str(e)[:200]))
                self.warnings += [w for w in heard.warnings if w.key not in {
                    x.key for x in self.warnings}]
                if who.ref is not None and who.key not in self.failures:
                    self._weigh()
                if on_cut is not None and (done + 1 == total or left[done + 1][1] != cut):
                    on_cut()

    def seen(self, ref):
        """``Seen``: cuántas de las filas que se predicen vio un modelo al entrenarlo."""
        if ref.version not in self._seen:
            plan = self.plan
            if plan.kind == SERIES:
                h = plan.setup.horizon
                found = known.of_series(ref, [(plan.series[i].values, range(end, min(
                    end + h, len(plan.series[i].values)))) for c in plan.cuts for i, end in c])
            else:
                rows = np.unique(np.concatenate([b for _, b in plan.cuts]))
                found = known.of_images(ref, [plan.files[i] for i in rows]) if plan.kind == IMAGE \
                    else known.of_table(ref, plan.attributes, plan.x[rows])
            self._seen[ref.version] = found
        return self._seen[ref.version]

    def _weigh(self):
        try:
            now = runtime.models().memory()
            self.memory = tuple(max(a, b) for a, b in zip(self.memory, now))
        except LocalizedError:
            pass                                  # no se sabe: no se enseña

    def _cell(self, who, cut, should_stop):
        plan = self.plan
        if plan.kind == SERIES:
            pasts = plan.pasts(cut)
            if who.ref is None:
                return references.forecast(who.name, pasts, plan.setup.horizon, should_stop)
            return self._forecast(who.ref, pasts)
        a, b = plan.cuts[cut]
        if who.ref is None:
            return references.learn(who.name, plan.x[a], plan.y[a], plan.x[b], plan.categorical,
                                    plan.classes, plan.setup.seed, should_stop)
        return (self._picture if plan.kind == IMAGE else self._table)(who.ref, a, b)

    def _ask(self, ref, kind):
        if ref.data != kind:
            raise ModelError("{} is not for this kind of data.", ref.name)
        runtime.require(ref)
        return dict(runtime.hooks(), device=self.plan.setup.device)

    def _table(self, ref, a, b):
        plan, asked = self.plan, self._ask(ref, TABLE)
        if plan.task not in ref.tasks:
            raise ModelError("{} cannot do this task.", ref.name)
        answer = runtime.models().predict_table(
            ref.version, plan.x[a], plan.y[a], plan.x[b], plan.task, classes=plan.classes or None,
            categorical=plan.categorical, quantiles=() if plan.classes else scores.LEVELS, **asked)
        runtime.tell(answer.warnings)
        cost = dict(predict=answer.seconds - answer.loading, loading=answer.loading,
                    device=answer.device or "")
        if plan.classes:
            proba = answer.arrays["proba"]
            return Guess(proba.argmax(axis=1).astype(float), proba, **cost)
        q = answer.arrays.get("quantiles")
        return Guess(answer.arrays["prediction"], None, None if q is None else np.sort(q, axis=1),
                     **cost)

    def _picture(self, ref, a, b):
        self._ask(ref, IMAGE)
        x, (each, loading, device) = self._represent(ref)
        plan, start = self.plan, time.perf_counter()
        head = Head.fit(x[a], plan.y[a], plan.classes)
        learnt = time.perf_counter() - start
        got = head.predict(x[b])
        predicted = time.perf_counter() - start - learnt
        value, proba = got if plan.classes else (got, None)
        return Guess(value, proba, None, learnt + each * len(a), predicted + each * len(b), loading,
                     device)

    def _represent(self, ref):
        """La representación se calcula una vez para todos los cortes: no aprende de los datos."""
        if ref.version not in self._shown:
            files, device = self.plan.files, self.plan.setup.device
            few = [files[i] for i in np.linspace(0, len(files) - 1, min(PROBE, len(files)),
                                                 dtype=int)]
            probe = runtime.models().embed_images(ref.version, few, device=device,
                                                  **runtime.hooks())
            x, bad = images.embed(ref, files, device)
            if bad:
                raise ModelError("{} images cannot be used: {}.", len(bad),
                                 images.explain(files, bad))
            self._shown[ref.version] = x
            self._spent[ref.version] = ((probe.seconds - probe.loading) / len(few), probe.loading,
                                        probe.device or "")
        return self._shown[ref.version], self._spent[ref.version]

    def _forecast(self, ref, pasts):
        asked = self._ask(ref, SERIES)
        answer = runtime.models().predict_series(
            ref.version, series.request(pasts), self.plan.setup.horizon, quantiles=scores.LEVELS,
            **asked)
        runtime.tell(answer.warnings)
        return Guess(np.asarray(answer.arrays["prediction"], dtype=float), None,
                     np.sort(answer.arrays["quantiles"], axis=2), None,
                     answer.seconds - answer.loading, answer.loading, answer.device or "")

    def _measure(self, guess, cut):
        plan = self.plan
        if plan.kind != SERIES:
            y = plan.y[plan.cuts[cut][1]]
            return scores.classification(y, guess.value, guess.proba) if plan.classes \
                else scores.regression(y, guess.value, guess.quantiles)
        out = {}
        for j, ((i, end), past) in enumerate(zip(plan.cuts[cut], plan.pasts(cut))):
            out[i] = scores.forecast(self._real(i, end), guess.value[j], scores.scale(past.values),
                                     guess.quantiles[j])
        return out

    def _real(self, i, end):
        return self.plan.series[i].values[end:end + self.plan.setup.horizon]

    # -- resumir -------------------------------------------------------------------------

    @property
    def finished(self):
        """Los cortes que han acabado todos los que no han fallado."""
        alive = [c.key for c in self.candidates if c.key not in self.failures]
        return [k for k in range(len(self.plan.cuts))
                if alive and all((c, k) in self.cells for c in alive)]

    @property
    def complete(self):
        return len(self.finished) == len(self.plan.cuts)

    def outcome(self, main=None):
        """``Outcome`` de lo que ya está acabado, comparando por ``main``."""
        plan, cuts = self.plan, self.finished
        main = main or scores.MAIN[plan.task][0]
        rows = [self._row(c, cuts) for c in self.candidates]
        up = scores.METRICS[main][1]
        usable = [r for r in rows if main in r.metrics]
        best = max((r for r in usable if r.who.ref is None),
                   key=lambda r: r.metrics[main] * (1 if up else -1), default=None)
        mine = [r for r in usable if r.who.ref is not None and r.fair]
        pairs = [(r, best) for r in mine if best is not None] + [
            (a, b) for i, a in enumerate(mine) for b in mine[i + 1:]]
        found = [self._compare(main, a.each[main], b.each[main], cuts) for a, b in pairs]
        fair = scores.holm([d.p for d in found])
        comparisons = [Comparison(a.who.key, b.who.key, replace(d, p=p))
                       for (a, b), d, p in zip(pairs, found, fair)]
        return Outcome(plan.task, main, rows, best.who.key if best else "", comparisons, len(cuts),
                       len(plan.cuts), plan.size, plan.notes + self.warnings, self.memory)

    def _compare(self, main, a, b, cuts):
        d = scores.better(main, np.asarray(a), np.asarray(b))
        if self.plan.kind == SERIES:
            return scores.of_series(d)
        size = [[len(p) for p in self.plan.cuts[k]] for k in cuts]
        return scores.of_cuts(d, *np.transpose(size))

    def _row(self, who, cuts):
        out = Row(who, failure=self.failures.get(who.key))
        if who.ref is not None:
            out.size = _weight(who.ref)
            out.seen = self.seen(who.ref)
        if out.failure is not None or not cuts:
            return out
        cells = [self.cells[who.key, k] for k in cuts]
        out.each = self._each(who, cuts)
        out.metrics = {m: float(np.nanmean(v)) for m, v in out.each.items()
                       if np.isfinite(v).any()}
        # la mediana: el primero lleva además lo que se prepara una sola vez
        out.predict = float(np.median([g.predict for g in cells]))
        out.learn = None if cells[0].learn is None else float(np.median([g.learn for g in cells]))
        out.loading = max(g.loading for g in cells)
        out.device = cells[-1].device
        out.intervals = cells[0].quantiles is not None
        return out

    def _each(self, who, cuts):
        """Medida -> un valor por corte o, en series, por serie: la media de sus orígenes."""
        found = [self.measures[who.key, k] for k in cuts]
        names = scores.OF_TASK[self.plan.task]
        if self.plan.kind == SERIES:
            of = {i: [f[i] for f in found if i in f] for i in sorted({i for f in found for i in f})}
            found = [{m: float(np.mean([v[m] for v in some if m in v])) for m in names
                      if any(m in v for v in some)} for some in of.values()]
        return {m: np.array([f.get(m, np.nan) for f in found]) for m in names
                if any(m in f for f in found)}

    # -- detalle -------------------------------------------------------------------------

    def reliability(self, key):
        """Curva de fiabilidad con todas las filas predichas (``scores.reliability``)."""
        cuts = self.finished
        if not self.plan.classes or key in self.failures or not cuts:
            return None
        y = np.concatenate([self.plan.y[self.plan.cuts[k][1]] for k in cuts])
        return scores.reliability(y, np.concatenate([self.cells[key, k].proba for k in cuts]))

    def intervals(self, key):
        """``(nivel, parte de los valores que queda por debajo)`` de cada cuantil, o ``None``."""
        plan, below = self.plan, []
        if plan.classes or key in self.failures:
            return None
        for k in self.finished:
            q = self.cells[key, k].quantiles
            if q is None:
                return None
            real = plan.y[plan.cuts[k][1]] if plan.kind != SERIES else np.array(
                [self._real(i, end) for i, end in plan.cuts[k]])
            below.append((real[..., None] <= q)[np.isfinite(real)])
        return (np.array(scores.LEVELS), np.concatenate(below).mean(axis=0)) if below else None

    def by_step(self, key):
        """Series: error de cada paso del horizonte, en la unidad del MASE. ``None`` si no hay."""
        cuts = self.finished
        if self.plan.kind != SERIES or key in self.failures or not cuts:
            return None
        of = {}
        for k in cuts:
            for j, ((i, end), past) in enumerate(zip(self.plan.cuts[k], self.plan.pasts(k))):
                real = self._real(i, end)
                of.setdefault(i, []).append(np.abs(real - self.cells[key, k].value[j])
                                            / scores.scale(past.values))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")       # un paso que no se sabe en ninguna
            return np.nanmean([np.nanmean(v, axis=0) for v in of.values()], axis=0)

    def results(self):
        """``Results`` de Orange con los que no han fallado, o ``None`` en series."""
        from Orange.evaluation import Results
        plan, cuts = self.plan, self.finished
        who = [c for c in self.candidates if c.key not in self.failures]
        if plan.kind == SERIES or not cuts or not who:
            return None
        tests = [plan.cuts[k][1] for k in cuts]
        ends = np.cumsum([0] + [len(t) for t in tests])
        where = np.concatenate(tests)
        out = Results(
            data=plan.data, domain=plan.data.domain, row_indices=plan.rows[where],
            actual=plan.y[where], score_by_folds=True,
            folds=[slice(a, b) for a, b in zip(ends, ends[1:])],
            predicted=np.array([np.concatenate([self.cells[c.key, k].value for k in cuts])
                                for c in who]),
            probabilities=np.array([np.concatenate([self.cells[c.key, k].proba for k in cuts])
                                    for c in who]) if plan.classes else None)
        out.failed = [False] * len(who)
        out.learner_names = [c.name for c in who]
        return out

    # -- guardar -------------------------------------------------------------------------

    def report(self, key, main=None):
        """Lo que se anota en el manifiesto: ni datos, ni nombres de columnas, ni rutas."""
        found = self.outcome(main)
        mine, against = found.row(key), found.against(key)
        if mine is not None and not mine.fair:
            said = known.message(mine.who.ref, mine.seen, self.plan.kind == SERIES)
            raise ModelError(said.key, *said.fmt)
        if not self.complete or against is None:
            raise ModelError("Only a finished evaluation, with its reference, can be saved.")
        best, d, s = found.row(found.best), against.difference, self.plan.setup
        columns = self.plan.data.domain.variables + self.plan.data.domain.metas
        place = lambda name: next((i for i, v in enumerate(columns) if name and v.name == name),
                                  None)
        divided = {"fingerprint": self.plan.cuts_print, "cuts": len(self.plan.cuts)}
        if self.plan.kind == SERIES:
            divided.update(horizon=s.horizon, origins=s.origins, time=place(s.time),
                           by=place(s.by), targets=[place(t) for t in s.targets])
        else:
            divided.update(folds=s.folds, repeats=s.repeats, rows=s.rows, group=place(s.group))
            if self.plan.kind == IMAGE:
                divided["image"] = place(images.find_variable(self.plan.data, s.image).name)
        return {
            "format": evaluations.FORMAT, "kind": self.plan.kind, "task": self.plan.task,
            "main": found.main, "metrics": dict(mine.metrics),
            "reference": {"name": best.who.name, "metrics": dict(best.metrics)},
            "beats_reference": d.value > 0,
            "difference": {"value": d.value, "low": d.low, "high": d.high, "p": d.p, "n": d.n,
                           "why": d.why, "compared": len(found.comparisons)},
            "partitions": divided, "seed": s.seed,
            "data": {"fingerprint": self.plan.data_print, "rows": self.plan.size,
                     "total": self.plan.total},
            "libraries": libraries(best.who.name), "device": mine.device,
            "cost": {"learn": mine.learn, "predict": mine.predict, "loading": mine.loading,
                     "ram_bytes": self.memory[0], "gpu_bytes": self.memory[1]}}


def _weight(ref):
    try:
        m = runtime.models().store.get(ref.version)
    except LocalizedError:
        return None
    return sum(f["size"] for f in m["files"].values())


def libraries(reference=""):
    """Versiones de lo que ha calculado: el motor y, en Orange, las referencias."""
    try:
        engine = runtime.models().engine.versions()
    except LocalizedError:
        engine = {}
    out = {k: engine[k] for k in ("torch", "tabicl", "tabpfn", "chronos-forecasting", "timesfm",
                                  "tabfm", "transformers", "timm") if k in engine}
    out["python"] = platform.python_version()
    for name in ["scikit-learn", "numpy"] + {
            references.CATBOOST: ["catboost"], references.SMOOTHING: ["statsmodels"]}.get(
                reference, []):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


# -- repetir --------------------------------------------------------------------------------------

SAME, DIFFERENT = "same", "different"
OTHER_DATA, OTHER_CUTS = "data", "cuts"


class NotRepeatable(ModelError):
    """A la evaluación guardada le falta algo de lo que hace falta para repetirla."""

    def __init__(self):
        super().__init__("That evaluation does not say how to repeat it.")


@dataclass
class Repeat:
    """Lo que ha salido al repetir una evaluación guardada."""
    verdict: str                  # SAME, DIFFERENT, OTHER_DATA u OTHER_CUTS
    rows: list = field(default_factory=list)      # (medida, antes, ahora, si coincide)
    reference: list = field(default_factory=list)
    device: str = ""
    changed: list = field(default_factory=list)   # (biblioteca, antes, ahora)


def setup_of(report, data):
    """El ``Setup`` con el que se hizo una evaluación guardada, sobre estos datos."""
    p, columns = report.partitions, data.domain.variables + data.domain.metas

    def name(i):
        if i is None:
            return ""
        if type(i) is not int or not 0 <= i < len(columns):
            raise ModelError("The data is not the one of that evaluation: it has other columns.")
        return columns[i].name

    def whole(key, least, most):
        v = p.get(key)
        if type(v) is not int or not least <= v <= most:
            raise NotRepeatable()
        return v
    seed = report.seed if type(report.seed) is int and 0 <= report.seed < 2 ** 31 else None
    if not report.repeatable or seed is None:
        raise NotRepeatable()
    device = "cpu" if report.device == "cpu" else "auto"
    if report.task == FORECAST:
        targets = p.get("targets")
        if not isinstance(targets, list) or not targets or None in targets:
            raise NotRepeatable()
        return SERIES, Setup(seed=seed, horizon=whole("horizon", 1, 10 ** 5),
                             origins=whole("origins", 1, 100), targets=tuple(map(name, targets)),
                             time=name(p.get("time")), by=name(p.get("by")), device=device)
    if report.task not in (CLASSIFICATION, REGRESSION):
        raise NotRepeatable()
    return IMAGE if "image" in p else TABLE, Setup(
        folds=whole("folds", 2, 1000), repeats=whole("repeats", 1, 1000), seed=seed,
        rows=None if p.get("rows") is None else whole("rows", 1, 10 ** 9),
        group=name(p.get("group")), image=name(p.get("image")), device=device)


def repeat(report, ref, data, progress=None, should_stop=None):
    """Vuelve a calcular una evaluación guardada (``Report``) y dice si sale lo mismo."""
    try:
        kind, setup = setup_of(report, data)
        plan = Plan.make(kind, data, setup, progress, should_stop)
    except NotRepeatable:
        raise
    except ModelError:                            # no se pueden partir igual: no son los mismos
        return Repeat(OTHER_DATA)
    if plan.data_print != report.fingerprint:
        return Repeat(OTHER_DATA)
    if plan.cuts_print != report.cuts:
        return Repeat(OTHER_CUTS)
    again = Evaluation(plan, [ref], only=(report.reference,))
    again.run(progress, should_stop)
    if ref.version in again.failures:
        raise _as_error(again.failures[ref.version])
    found = again.outcome(report.main if report.main in scores.OF_TASK[plan.task] else None)
    mine = found.row(ref.version)
    rows = _side(report.metrics, mine.metrics, plan)
    other = found.row(report.reference)
    now = libraries(report.reference)
    return Repeat(SAME if rows and all(r[3] for r in rows) else DIFFERENT, rows,
                  _side(report.reference_metrics, other.metrics, plan)
                  if other is not None and other.failure is None else [], mine.device,
                  [(k, str(v), now[k]) for k, v in report.libraries.items()
                   if k in now and v != now[k]])


def _as_error(message):
    return ModelError(message.key, *message.fmt)


def _side(before, now, plan):
    rows = plan.predicted
    return [(m, before[m], now.get(m), m in now and abs(before[m] - now[m]) <= tolerance(
        m, before[m], rows)) for m in scores.OF_TASK[plan.task] if m in before]


def tolerance(metric, value, rows):
    """Cuánto puede cambiar una medida al repetirla y seguir siendo la misma evaluación.

    El procesador y la GPU no redondean igual. Medido con el motor real (TabICLv2, Chronos-2,
    DINOv2 y MobileNetV4, en nueve juegos de datos), eso mueve las medidas menos de una parte en
    100.000 y no cambió ninguna fila de clase. Se admite 100 veces más, una parte en 1.000, por si
    cambian las bibliotecas. En las que cuentan aciertos, o el orden de las filas, basta una fila en el
    límite para dar un salto: se admite además lo que mueven dos de todas las predichas.
    """
    if metric in ("auc", "mcc", "f1", "accuracy", "ece", "coverage"):
        return .001 + 4 / max(rows, 1)
    if metric == "r2":
        return .001
    return .001 * abs(value) + (1e-6 if metric in ("logloss", "brier") else 0)


# -- cuánto va a tardar ---------------------------------------------------------------------------

SLOW = {"tabfm": 11}              # veces lo que tarda TabICL


def estimate(kind, setup, refs, rows, columns=0, classes=0, length=0, cycle=1):
    """Segundos, a ojo y antes de calcular nada, con lo medido en un Mac con M4 Max. ``rows``: filas
    o series; ``length``: valores de cada una; ``cycle``: el más largo que cabe esperar, porque con él
    tarda más el suavizado (medido, por serie: 0,06 s con 168 y 0,45 s con 1.440). Tras el primer corte
    vale ``Evaluation.remaining``."""
    models = len(refs)
    start = 5 + 3 * models                        # abrir el motor y cargar
    pace = sum(SLOW.get(r.key.split("-")[0], 1) for r in refs)
    if kind == SERIES:
        smoothing = .01 + 3e-4 * (cycle if length >= 2 * cycle + 3 else 1)
        return start + setup.origins * rows * (models * (.003 + 1.1e-5 * length) + smoothing)
    n, cuts = min(rows, setup.rows or rows), setup.folds * setup.repeats
    if kind == IMAGE:
        start += n * (.01 + .015 * models)
        columns, pace = 3 * PIXELS ** 2, 0
    learnt = n * (1 - 1 / setup.folds)
    trees = .3 + max(classes if classes > 2 else 1, 1) * columns * (
        min(.012, 4e-5 * learnt) + 7e-6 * learnt)         # con pocas filas, árboles más pequeños
    return start + cuts * (trees + pace * (.15 + n * (2e-4 + 4e-6 * columns) + 9e-9 * n ** 2))
