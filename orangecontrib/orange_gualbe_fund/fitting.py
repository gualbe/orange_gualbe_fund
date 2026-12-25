# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Entrenar con los datos de Orange, sin que el modelo vea lo que luego servirá para medirlo.

1. ``Fitting.make`` reparte las filas en tres partes **antes** de calcular nada: aprender, validar
   (decide cuándo parar) y apartar (solo para medir al final). Con una columna de grupo, un grupo
   entero va a una sola parte; las filas idénticas también. En las series, lo apartado y lo de
   validar son los últimos pasos.
2. ``Fitting.run`` entrena (``core.trainer``) y ``Fitting.measure`` mide el resultado con las filas
   apartadas, junto al modelo sin ajustar y a una referencia sencilla.
3. ``Fitting.held_out`` es la tabla con lo apartado, para seguir evaluando sin trampas.
"""
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from . import evaluate, images, known, runtime, scores, series
from .core import cancel, recipe as recipes, seen, setup as machine, trainer
from .core.adapters.base import ModelError
from .core.catalog import FORECAST, IMAGE, SERIES, TABLE
from .core.design import CLASSES, SCRATCH
from .core.files import fingerprint
from .core.reference import ModelRef
from .core.training import Trainings
from .i18n import LocalizedMessage
from .learner import task_of

MIN_TRAIN, MIN_CHECK = 16, 6
LEARN, CHECK, APART = 0, 1, 2
RESAMPLES = 1000


@dataclass(frozen=True)
class Setup:
    """Lo que elige el usuario, además del diseño."""
    apart: float = .2             # parte que se aparta para medir; 0: ninguna
    check: float = .15            # parte del resto para decidir cuándo parar
    seed: int = 0
    group: str = ""
    image: str = ""
    horizon: int = 12
    targets: tuple = ()
    time: str = ""
    by: str = ""
    device: str = "auto"
    recipe: tuple = ()            # ((clave, valor), …): lo que cambia de la receta propuesta


# -- repartir -------------------------------------------------------------------------------------

def _same_rows(x):
    """Un número por fila, el mismo en las que son idénticas."""
    if not x.shape[1]:
        return np.arange(len(x))
    # por sus bytes: como números, un valor desconocido no es igual a otro desconocido
    plain = np.ascontiguousarray(evaluate._plain(x))      # pylint: disable=protected-access
    whole = plain.view(np.dtype((np.void, plain.itemsize * plain.shape[1]))).ravel()
    return np.unique(whole, return_inverse=True)[1].ravel()


def _too_large(x):
    """Lo que no cabe en los 32 bits con que calculan los modelos. Un hueco sí vale."""
    with np.errstate(invalid="ignore"):
        return np.abs(np.asarray(x, dtype=float)) > np.finfo(np.float32).max


def _infinite(plan):
    """Las columnas con valores que ningún modelo admite, para decirlo; o "" si no las hay."""
    names = [] if plan.files is not None else [
        a.name for a, bad in zip(plan.attributes, _too_large(plan.x).any(axis=0)) if bad]
    if _too_large(plan.y).any():
        names.append(plan.data.domain.class_var.name)
    return series._some(names) if names else ""               # pylint: disable=protected-access


def _joined(a, b):
    """Grupos en los que dos filas van juntas si lo van en ``a`` o en ``b``."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(a)
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    links = coo_matrix((np.ones(n), (a, b + a.max() + 1)), shape=[a.max() + b.max() + 2] * 2)
    return connected_components(links, directed=False)[1][a]


def split(y, discrete, group, share, seed, part):
    """Filas (como verdadero o falso) que van aparte: ``share`` del total, con las clases en su
    proporción y sin partir un grupo."""
    out = np.zeros(len(y), dtype=bool)
    if share <= 0:
        return out
    k = max(2, int(round(1 / share)))
    random = np.random.RandomState([seed, 100 + part])
    groups = group if group is not None and len(np.unique(group)) < len(y) else None
    if groups is not None and len(np.unique(groups)) < 3:
        return out
    where = evaluate._parts(y, discrete, groups, k, random)   # pylint: disable=protected-access
    return where == 0


@dataclass
class Fitting:
    """Un entrenamiento preparado: qué se aprende de qué, y todo lo que hay que contar antes."""
    design: object
    data: object
    setup: Setup
    task: str
    order: trainer.Order
    parts: np.ndarray = None      # a qué parte va cada fila de la tabla; -1: no se usa
    ends: list = None             # series: (hasta dónde se aprende, hasta dónde se valida)
    many: object = None
    notes: list = field(default_factory=list)
    validation: object = None     # tabla de validación, si la da el usuario
    checked: int = 0              # cuántas filas de ella sirven

    @property
    def recipe(self):
        return self.order.recipe

    @property
    def key(self):
        return self.order.key

    def counts(self):
        """``(aprender, validar, apartar)``, en filas o en pasos."""
        if self.parts is None:
            total = lambda f: int(sum(f(i) for i in range(len(self.ends))))
            size = lambda i: len(self.many.series[i].values)
            return (total(lambda i: self.ends[i][0]),
                    total(lambda i: self.ends[i][1] - self.ends[i][0]),
                    total(lambda i: size(i) - self.ends[i][1]))
        n = [int((self.parts == k).sum()) for k in (LEARN, CHECK, APART)]
        if self.validation is not None:
            n[1] = self.checked
        return tuple(n)

    # -- preparar ------------------------------------------------------------------------

    @classmethod
    def make(cls, design, data, setup, validation=None, progress=None, should_stop=None):
        """Falla con un mensaje claro si con estos datos no se puede entrenar."""
        out = cls._of_series(design, data, setup) if design.data == SERIES else cls._of_rows(
            design, data, setup, validation, progress, should_stop)
        out.order.settings = asdict(setup)
        return out

    @classmethod
    def _of_rows(cls, design, data, setup, validation, progress, should_stop):
        if data is None:
            return cls._synthetic(design, setup)
        domain, scratch = data.domain, design.mode == SCRATCH
        if domain.class_var is None:
            raise ModelError("The data has several targets: choose one with Select Columns."
                             if domain.class_vars else
                             "The data has no target: choose one with Select Columns.")
        _no_copying(domain.class_var)
        kind, task = design.data, task_of(domain)
        if kind == TABLE and scratch and design.task != task:
            raise ModelError("The design is for another task: choose the one of the target in Model "
                             "Designer.")
        if kind == TABLE and not scratch and task not in design.base.tasks:
            raise ModelError("{} cannot do this task.", design.base.name)
        try:
            plan = evaluate.Plan.make(kind, data, evaluate.Setup(
                folds=2, repeats=1, seed=setup.seed, group=setup.group, image=setup.image,
                device=setup.device), progress, should_stop)
        except evaluate.TooFewRows as e:
            raise ModelError("To train a model, at least {} rows with a known target are needed, "
                             "and there are {}.", MIN_TRAIN + MIN_CHECK, e.message.fmt[1]) from None
        wrong = _infinite(plan)
        if wrong:
            raise ModelError("There are infinite or far too large values in: {}. Correct them, or "
                             "remove those rows, to train.", wrong)
        notes = [n for n in plan.notes if n.key not in _OF_CUTS]
        y, n = plan.y, plan.classes
        if n > CLASSES and kind == TABLE and scratch and len(np.unique(y)) > CLASSES:
            raise ModelError("This model works with up to {} classes, and there are {}.", CLASSES,
                             len(np.unique(y)))
        group = evaluate._variable(data, setup.group)      # pylint: disable=protected-access
        if group is not None:
            column = data.get_column(group)[plan.rows] if group.is_continuous else series.codes(
                data, group)[1][plan.rows]
            group = np.asarray(column, dtype=float)
        same = _same_rows(plan.x)
        together = same if group is None else _joined(group, same)
        apart = split(y, bool(n), together, setup.apart, setup.seed, 0)
        rest = np.flatnonzero(~apart)
        check = np.zeros(len(y), dtype=bool)
        if validation is None:
            check[rest] = split(y[rest], bool(n), together[rest], max(setup.check, .05), setup.seed,
                                1)
        if setup.apart and not apart.any():
            notes.append(LocalizedMessage("The rows cannot be set aside without breaking a group."))
        learn = ~apart & ~check
        parts = np.full(len(data), -1)
        parts[plan.rows] = np.where(apart, APART, np.where(check, CHECK, LEARN))
        out = cls(design, data, setup, task, None, parts, notes=notes, validation=validation)
        vx, vy, files = out._validation(plan, check, validation, progress, should_stop)
        if learn.sum() < MIN_TRAIN or len(vy) < MIN_CHECK:
            raise ModelError("There are too few rows to train: {} to learn from and {} to decide "
                             "when to stop. At least {} and {} are needed.", int(learn.sum()),
                             len(vy), MIN_TRAIN, MIN_CHECK)
        if len(np.unique(y[learn])) < 2:
            raise ModelError("The rows to learn from have only one class." if n else
                             "The target is the same in all the rows: there is nothing to predict.")
        if n:
            cases = np.bincount(y[learn].astype(int), minlength=n)
            few = [domain.class_var.values[i] for i in np.flatnonzero((cases < 3) & (np.bincount(
                y.astype(int), minlength=n) > 0))]
            if few:
                notes.append(LocalizedMessage(
                    "There are fewer than three rows to learn from in: {}. The model will hardly "
                    "learn them.", series._some(few)))         # pylint: disable=protected-access
        out._build(plan, learn, check, vx, vy, files, apart)
        return out

    def _validation(self, plan, check, table, progress, should_stop):
        """``(columnas, objetivo, imágenes)`` con los que se decide cuándo parar."""
        if table is None:
            return (plan.x[check], plan.y[check],
                    None if plan.files is None else [plan.files[i] for i in np.flatnonzero(check)])
        same = table.transform(self.data.domain)
        if same.domain.class_var is None or np.isnan(same.Y.astype(float)).all():
            raise ModelError("The validation data has no known values of the target.")
        try:
            other = evaluate.Plan.make(plan.kind, same, evaluate.Setup(
                folds=2, repeats=1, group=self.setup.group, image=self.setup.image,
                device=self.setup.device), progress, should_stop)
        except evaluate.TooFewRows as e:
            raise ModelError("The validation data has too few rows with a known target: at least {} "
                             "are needed, and there are {}.", *e.message.fmt) from None
        wrong = _infinite(other)
        if wrong:
            raise ModelError("There are infinite or far too large values in the validation data, "
                             "in: {}. Correct them, or remove those rows, to train.", wrong)
        # con filas de «Data» la parada no diría nada, y con las apartadas se colarían en la medida
        if plan.files is None:
            same = _same_rows(np.vstack([plan.x, other.x]))
            new = ~np.isin(same[len(plan.x):], same[:len(plan.x)])
        else:
            have = set(images.digests(plan.files))
            new = np.array([d not in have for d in images.digests(other.files)], dtype=bool)
        if not new.any():
            raise ModelError("All the rows of the validation data are also in the data: use "
                             "different ones, or disconnect it.")
        if not new.all():
            self.notes.append(LocalizedMessage(
                "{} rows of the validation data are also in the data, and are not used to decide "
                "when to stop.", int((~new).sum())))
        self.checked = int(new.sum())
        return other.x[new], other.y[new], None if other.files is None else [
            f for f, ok in zip(other.files, new) if ok]

    def _build(self, plan, learn, check, vx, vy, files, apart):
        design, setup, n = self.design, self.setup, plan.classes
        y = plan.y[learn]
        shape = recipes.Shape(rows=len(y), columns=plan.x.shape[1])
        recipe = _recipe(design, shape, setup)
        params, arrays = {"classes": n or None}, {"y": y, "y_val": vy}
        attributes = plan.attributes
        columns = lambda rows: known.columns(attributes, plan.x[rows])
        if design.data == TABLE and design.mode == SCRATCH:
            # aprende solo de tablas inventadas: los datos sirven para medirlo
            params, arrays, prints, record = {}, {}, [], None
            self.notes.append(LocalizedMessage(
                "The model learns to learn from invented tables: your data is not used to train it, "
                "only to compare it at the end."))
        elif design.data == TABLE:
            arrays.update(X=plan.x[learn], X_val=vx)
            prints = [fingerprint(*(evaluate._plain(a)          # pylint: disable=protected-access
                                    for a in (plan.x[learn], y, vx, vy)))]
            used = np.vstack([plan.x[learn], vx])
            record = seen.Record.of_table(
                runtime.models().store.root, known.columns(attributes, used),
                columns(apart) if apart.any() else None)
        else:
            mine = [plan.files[i] for i in np.flatnonzero(learn)]
            params.update(paths=mine, paths_val=files)
            digests = images.digests(mine + files)
            prints = [fingerprint(evaluate._plain(y),           # pylint: disable=protected-access
                                  evaluate._plain(vy))] + digests
            record = seen.Record.of_images(runtime.models().store.root, digests)
        about = {"fingerprint": plan.data_print, "rows": int(learn.sum()), "validation": len(vy),
                 "apart": int(apart.sum())}
        if design.data == TABLE:
            about["columns"] = plan.x.shape[1]
        if n:
            about["classes"] = n
        if record is None:
            about = {}
        self.order = trainer.Order(design, self.task, recipe, params, arrays, prints, about,
                                   record, setup.device)

    @classmethod
    def _synthetic(cls, design, setup):
        """Un modelo propio de tablas o de series no necesita datos para entrenarse."""
        if design.mode != SCRATCH or design.data == IMAGE:
            raise ModelError("Connect the data to train the model with.")
        out = cls(design, None, setup, design.task or FORECAST, None, notes=[LocalizedMessage(
            "Without data, the model learns only from invented examples and is not compared with "
            "any other.")])
        params, arrays = {}, {}
        if design.data == SERIES:
            params = {"series": 0, "cuts": []}
        recipe = _recipe(design, recipes.Shape(horizon=setup.horizon, longest=512), setup)
        out.parts = np.zeros(0, dtype=int)
        out.order = trainer.Order(design, out.task, recipe, params, arrays, [], {}, None,
                                  setup.device)
        return out

    @classmethod
    def _of_series(cls, design, data, setup):
        if data is None:
            return cls._synthetic(design, setup)
        find = lambda name: evaluate._variable(data, name)     # pylint: disable=protected-access
        targets = [find(t) for t in setup.targets]
        if not targets or None in targets:
            raise ModelError("Choose at least one column to forecast.")
        many = series.read(data, targets, find(setup.time), find(setup.by))
        wrong = [s.name for s in many.series if _too_large(s.values).any()]
        if wrong:
            raise ModelError("There are infinite or far too large values in: {}. Correct them, or "
                             "remove those rows, to train.",
                             series._some(wrong))              # pylint: disable=protected-access
        h, ends, short = setup.horizon, [], []
        for s in many.series:
            n = len(s.values)
            # lo apartado y lo de validar, en horizontes enteros y siempre al final
            apart = h * max(1, int(round(setup.apart * n / h))) if setup.apart else 0
            check = h * max(1, int(round(setup.check * (n - apart) / h)))
            learn = n - apart - check
            if learn < max(2 * h, 16) or np.isfinite(s.values[:max(learn, 0)]).sum() < 16 \
                    or not scores.scale(s.values[:learn]) > 0:
                short.append(s.name)
                learn = check = 0
                apart = n
            ends.append((learn, learn + check))
        notes = list(many.notes)
        if len(short) == len(ends):
            raise ModelError("The series are too short, or do not change enough, to train with a "
                             "horizon of {} steps: use a shorter one.", h)
        if short:
            notes.append(LocalizedMessage("{} series are too short or do not change, and are not used "
                                          "to train: {}.", len(short),
                                          series._some(short)))  # pylint: disable=protected-access
        out = cls(design, data, setup, FORECAST, None, ends=ends, many=many, notes=notes)
        used = [(s.values[:b], a) for s, (a, b) in zip(many.series, ends) if a]
        shape = recipes.Shape(rows=len(used), longest=max(len(y) for y, _ in used), horizon=h)
        arrays = {"target/%d" % i: np.asarray(y, dtype=float) for i, (y, _) in enumerate(used)}
        plain = evaluate._plain                                # pylint: disable=protected-access
        record = seen.Record.of_series(
            runtime.models().store.root, [y for y, _ in used],
            [(s.values, b) for s, (a, b) in zip(many.series, ends) if a and len(s.values) > b])
        steps = out.counts()
        out.order = trainer.Order(
            design, FORECAST, _recipe(design, shape, setup),
            {"series": len(used), "cuts": [int(a) for _, a in used]}, arrays,
            [fingerprint(*(plain(y) for y, _ in used))],
            {"fingerprint": fingerprint(*(plain(s.values) for s in many.series)),
             "series": len(used), "steps": steps[0], "validation": steps[1], "apart": steps[2],
             "horizon": h}, record, setup.device)
        return out

    # -- entrenar y medir ----------------------------------------------------------------

    def problem(self):
        """``LocalizedMessage`` de por qué no se puede empezar, o ``None``."""
        return trainer.problem(runtime.models(), self.order)

    def existing(self):
        """La versión que ya salió de este mismo entrenamiento, o ``None``."""
        return trainer.existing(runtime.models(), self.key)

    def paused(self):
        """``Job`` de este entrenamiento, si está a medias."""
        return Trainings(runtime.models().store.root).get(self.key)

    def run(self, progress=None, on_event=None, should_stop=None, finish=False):
        return trainer.train(runtime.models(), self.order, progress, on_event, should_stop, finish)

    def held_out(self):
        """La tabla con lo que el modelo no ha visto, o ``None``. En las series es la tabla entera:
        para pronosticar hace falta lo de antes."""
        if self.data is None:
            return None
        if self.parts is None:
            return self.data if self.setup.apart else None
        rows = np.flatnonzero(self.parts == APART)
        if not len(rows):
            return None
        out = self.data[rows]
        out.name = "%s (held out)" % self.data.name
        return out

    def _plan(self):
        """La medida final: aprender de todo lo que no se ha apartado y predecir lo apartado."""
        s = self.setup
        if self.design.data == SERIES:
            most = max((len(o.values) - b) // s.horizon
                       for o, (a, b) in zip(self.many.series, self.ends) if a)
            return evaluate.Plan.make(SERIES, self.data, evaluate.Setup(
                horizon=s.horizon, origins=min(most, 5), targets=s.targets, time=s.time, by=s.by,
                device=s.device)) if most else None
        plan = evaluate.Plan.make(self.design.data, self.data, evaluate.Setup(
            folds=2, repeats=1, seed=s.seed, group=s.group, image=s.image, device=s.device))
        parts = self.parts[plan.rows]
        a, b = np.flatnonzero((parts == LEARN) | (parts == CHECK)), np.flatnonzero(parts == APART)
        if not len(b) or len(np.unique(plan.y[a])) < 2:
            return None
        plan.cuts, plan.notes = [(a, b)], []
        plan.cuts_print = fingerprint(plan.rows.astype(np.int64), a, b)
        return plan

    def measure(self, trained, progress=None, should_stop=None):
        """``Result`` con las filas apartadas, o ``None`` si no se apartó ninguna."""
        plan = self._plan() if self.data is not None else None
        if plan is None:
            return None
        models, refs = runtime.models(), []
        if trained is not None:
            refs.append(ModelRef.of_manifest(trained, models.catalog))
        before = self.design.base
        if before is None:                          # uno propio se compara con el descargado
            from .core.reference import default
            other = default(models, self.design.data)
            try:
                models.store.spec(other.version)
                before = other
            except Exception:  # pylint: disable=broad-except
                before = None
        if before is not None:
            refs.append(before)
        found = evaluate.Evaluation(plan, refs)
        found.run(progress, should_stop)
        group = None
        if self.parts is not None and self.setup.group:
            var = evaluate._variable(self.data, self.setup.group)  # pylint: disable=protected-access
            group = (self.data.get_column(var) if var.is_continuous else series.codes(
                self.data, var)[1])[plan.rows[plan.cuts[0][1]]]
        out = Result(found, trained and trained["id"], before, group)
        out.compare(should_stop)
        return out


def mismatch(design, data):
    """Por qué un diseño no vale para unos datos (``LocalizedMessage``), o ``None``. Al momento: no
    reparte las filas ni abre las imágenes."""
    domain, cv = data.domain, data.domain.class_var
    if design.data == SERIES:
        return None if series.numeric(domain) else LocalizedMessage(
            "Choose at least one column to forecast.")
    if design.data == IMAGE and not images.columns(data):
        return LocalizedMessage("The data has no column with images.")
    if cv is None:
        return LocalizedMessage("The data has several targets: choose one with Select Columns."
                                if domain.class_vars else
                                "The data has no target: choose one with Select Columns.")
    if design.data == TABLE:
        if not domain.attributes:
            return LocalizedMessage("The data has no columns to learn from.")
        task = task_of(domain)
        if design.base is None and design.task != task:
            return LocalizedMessage("The design is for another task: choose the one of the target in "
                                    "Model Designer.")
        if design.base is not None and task not in design.base.tasks:
            return LocalizedMessage("{} cannot do this task.", design.base.name)
        if design.base is None and cv.is_discrete and len(cv.values) > CLASSES:
            return LocalizedMessage("This model works with up to {} classes, and there are {}.",
                                    CLASSES, len(cv.values))
    return None


def shape(design, data, horizon=12):
    """``Shape`` de lo que habrá para aprender, con las proporciones de siempre."""
    learn = (1 - Setup.apart) * (1 - Setup.check)
    if design.data == SERIES:
        return recipes.Shape(1, 1, int(learn * len(data)), horizon)
    known_ = int(np.isfinite(data.Y.astype(float)).sum()) if data.domain.class_var else len(data)
    return recipes.Shape(int(learn * known_), len(data.domain.attributes))


_OF_CUTS = ("In {} of the {} cuts there are classes to predict that are not among the rows to learn "
            "from: nobody can get them right there.",
            "{} cuts are left out for everyone: all their rows to learn from have the same target.",
            "There are only {} groups: the data is divided into {} parts.")


def _no_copying(target):
    """Enseñar a un modelo con lo que contesta otro puede estar prohibido por su licencia."""
    names = {e.name.lower() for e in runtime.models().catalog if "distillation" in e.forbids}
    text = target.name.lower()
    if any(n in text or n.split()[0].split("-")[0] in text.split() for n in names):
        raise ModelError("The target looks like the predictions of {}: its licence does not let you "
                         "train other models with them.", target.name)


def usual(design, shape, seed=0):
    """La receta con la que empezar: la de siempre, o con menos datos por paso si no cabe."""
    return recipes.shrink(design, recipes.default(design, shape, seed), trainer.parameters(
        runtime.models(), design), machine.total_memory(), shape.columns)


def _recipe(design, shape, setup):
    out = usual(design, shape, setup.seed)
    out.update((k, v) for k, v in setup.recipe if k in out)
    return recipes.check(out)


# -- el resultado -------------------------------------------------------------------------------

@dataclass
class Result:
    """La medida final: el modelo entrenado, el de antes y las referencias, con las mismas filas."""
    evaluation: evaluate.Evaluation
    trained: str                  # versión nueva, o ``None`` si no la hay
    before: object                # el modelo sin ajustar (o el descargado, si es propio)
    group: np.ndarray = None      # de qué grupo es cada fila medida
    gains: dict = field(default_factory=dict)

    def outcome(self):
        return self.evaluation.outcome()

    def compare(self, should_stop=None):
        """Calcula lo que da ``gain``. Lleva un rato: se hace una vez, en el hilo que mide."""
        found, drawn = self.outcome(), {}
        for against, other in (("before", self.before and self.before.version),
                               ("reference", found.best)):
            ends = [found.row(k) for k in (self.trained, other) if k]
            self.gains[against] = None if len(ends) < 2 or any(
                r is None or found.main not in r.metrics for r in ends) else resampled(
                    self.evaluation, found.main, self.trained, other, self.group, drawn=drawn,
                    should_stop=should_stop)

    def gain(self, against="before"):
        """``Difference`` del modelo entrenado frente al de antes o a la mejor referencia
        ("reference"), con su intervalo por remuestreo; ``None`` si alguno de los dos no se pudo
        medir. No calcula nada: se puede pedir desde la ventana."""
        return self.gains[against]

    @property
    def rows(self):
        """Cuántas filas, o series, se han medido."""
        plan = self.evaluation.plan
        return plan.size if plan.kind == SERIES else len(plan.cuts[0][1])

    def report(self):
        """La medida, para anotarla en la versión. Sus filas no salen de ``Plan.make``: por eso no se
        puede repetir desde Foundation Evaluation, que dirá que se reparten de otra manera."""
        out, d = self.evaluation.report(self.trained), self.gain("reference")
        if d is not None:
            out["difference"] = {"value": d.value, "low": d.low, "high": d.high, "p": d.p, "n": d.n,
                                 "why": d.why, "compared": 1}
        out["partitions"]["held_out"] = True
        out["data"]["rows"] = self.rows
        return out


def resampled(evaluation, main, a, b, group=None, seed=0, drawn=None, should_stop=None):
    """Cuánto mejora ``a`` a ``b`` y entre qué valores, cambiando al azar las filas medidas. Con
    ``group``, se cambian grupos enteros: sus filas se parecen y no cuentan por separado.

    ``drawn``: diccionario donde deja lo que calcula de cada modelo. Con los mismos ``main``,
    ``group`` y ``seed`` las filas que tocan son las mismas, y sirve para la siguiente comparación.
    """
    plan, g = evaluation.plan, np.random.RandomState([seed, 11])
    if plan.kind == SERIES:
        found = evaluation.outcome(main)
        each = [found.row(k).each[main] for k in (a, b)]
        d = scores.better(main, *each)
        return scores.of_series(d)
    (_, rows), = plan.cuts
    y, n = plan.y[rows], len(rows)
    if group is None:
        draw = lambda: g.randint(0, n, n)
    else:
        members = [np.flatnonzero(group == k) for k in np.unique(group)]
        draw = lambda: np.concatenate([members[i] for i in g.randint(0, len(members), len(members))])
        n = len(members)
    drawn = {} if drawn is None else drawn
    todo = {}
    for k in {a, b} - set(drawn):
        guess = evaluation.cells[k, 0]
        todo[k] = scores.single(main, y, guess.value, guess.proba if plan.classes else None)
        drawn[k] = [todo[k](np.arange(len(y)))]            # la primera, con las filas tal cual
    for _ in range(RESAMPLES if len(y) <= 2000 else 200) if todo else ():
        cancel.check(should_stop)
        # estas cuentas son tan cortas que no sueltan el intérprete: sin esta pausa, la ventana espera
        # 5 ms cada vez que lee algo del disco, y se nota
        time.sleep(1e-4)
        some = draw()
        for k, value in todo.items():
            drawn[k].append(value(some))
    d, *draws = scores.better(main, np.array(drawn[a]), np.array(drawn[b]))
    draws = np.array(draws)
    draws = draws[np.isfinite(draws)]
    if len(draws) < 100 or n < scores.MIN_CUTS:
        return scores.Difference(float(d), None, None, None, n, "few")
    low, high = np.percentile(draws, [2.5, 97.5])
    p = min(1., 2 * min((draws <= 0).mean(), (draws >= 0).mean()) + 1 / len(draws))
    return scores.Difference(float(d), float(low), float(high), float(p), n)

