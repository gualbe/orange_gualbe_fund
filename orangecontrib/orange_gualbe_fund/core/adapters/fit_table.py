# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Entrenar modelos de tablas: ajustar TabICL a unos datos, o uno propio con tablas sintéticas.

Cada paso enseña al modelo a predecir unas filas a partir de otras, que es como se usa después.
La preparación de los datos es la de la biblioteca ``tabicl`` (BSD-3), y el generador de tablas
sintéticas también.
"""
import numpy as np

from .base import ModelError
from .tuning import Problem, seeded

MOST = 5000                   # filas de las que aprende el modelo cada vez que se mide
CHECK = 2000                  # filas con las que se mide
QUERY = .25                   # parte de las filas de un paso que hay que predecir


def pinball(q, y):
    """Error de los cuantiles, repartidos por igual entre 0 y 1 como en TabICL."""
    import torch
    levels = torch.linspace(0., 1., q.shape[-1] + 2, device=q.device, dtype=q.dtype)[1:-1]
    wrong = y.unsqueeze(-1) - q
    return torch.maximum(levels * wrong, (levels - 1) * wrong).mean()


class TableTuning(Problem):
    """Ajustar con las filas del usuario."""

    def __init__(self, adapter, model, names, recipe, params, arrays):
        super().__init__(model.module, names, recipe, model.device)
        self.adapter, self.model = adapter, model
        self.kind = params["task"]
        self.x, self.y = np.asarray(arrays["X"], float), np.asarray(arrays["y"], float)
        self.vx, self.vy = np.asarray(arrays["X_val"], float), np.asarray(arrays["y_val"], float)
        self.classes = params.get("classes")
        self.most = getattr(model.module, "max_classes", 0) or 0

    @property
    def discrete(self):
        return self.kind == "classification"

    def _choose(self, step):
        """``(filas de las que se aprende, filas que predecir)`` de un paso."""
        g, n = seeded(self.recipe["seed"], step), len(self.y)
        rows = g.permutation(n)[:self.recipe["rows"]]
        if self.discrete:
            found, many = np.unique(self.y[rows], return_counts=True)
            found = found[many > 1]                  # una sola fila no se puede aprender y predecir
            if len(found) > self.most:               # el modelo distingue unas cuantas a la vez
                found = g.choice(found, self.most, replace=False)
            rows = rows[np.isin(self.y[rows], found)]
            if len(found) < 2:
                return None
        cut = max(1, int(len(rows) * QUERY))
        new, known = rows[:cut], rows[cut:]
        if self.discrete:
            new = new[np.isin(self.y[new], np.unique(self.y[known]))]
            if len(np.unique(self.y[known])) < 2:
                return None
        return (known, new) if len(new) and len(known) > 1 else None

    def loss(self, step):
        import torch
        from tabicl._sklearn.preprocessing import EnsembleGenerator, TransformToNumerical
        chosen = self._choose(step)
        if chosen is None:
            return None
        known, new = chosen
        y, target = self.y[known], self.y[new]
        if self.discrete:
            _, y = np.unique(y, return_inverse=True)
            target = np.searchsorted(np.unique(self.y[known]), target)
        else:
            mean, scale = y.mean(), y.std()          # solo de las filas de las que aprende
            if not scale > 1e-12 * max(1., abs(mean)):
                return None
            y, target = (y - mean) / scale, (target - mean) / scale
        code = TransformToNumerical()
        a, b = code.fit_transform(self.x[known]), code.transform(self.x[new])
        ready = EnsembleGenerator(classification=self.discrete, n_estimators=2,
                                  random_state=int(seeded(self.recipe["seed"], step, 1).integers(
                                      2 ** 31)))
        ready.fit(np.asarray(a, float), y)
        xs, ys, wanted = [], [], []
        for method, (x, known_y) in ready.transform(np.asarray(b, float), mode="both").items():
            xs.append(x)
            ys.append(known_y)
            for _, order in ready.ensemble_configs_[method]:
                wanted.append(np.asarray(order)[target.astype(int)] if self.discrete else target)
        put = lambda v, kind=torch.float32: torch.from_numpy(np.asarray(v)).to(kind).to(self.device)
        out = self.net(put(np.concatenate(xs)), put(np.concatenate(ys)))
        wanted = np.stack(wanted)
        if self.discrete:
            n = int(y.max()) + 1
            return torch.nn.functional.cross_entropy(
                out[..., :n].reshape(-1, n), put(wanted, torch.long).reshape(-1))
        return pinball(out, put(wanted).clamp(-20, 20))

    def measure(self):
        """Error al predecir las filas de validación aprendiendo de las de entrenar."""
        g = seeded(0, 0, 7)
        rows = np.sort(g.permutation(len(self.y))[:MOST])
        check = np.sort(g.permutation(len(self.vy))[:CHECK])
        self.training(False)
        x, y, new, real = self.x[rows], self.y[rows], self.vx[check], self.vy[check]
        params = {"task": self.kind, "classes": self.classes, "options": {"n_estimators": 4}}
        _, out = self.adapter.predict(self.model, params, {
            "X_train": x, "y_train": y, "X_test": new}, _Quiet)
        if self.discrete:
            p = out["proba"][np.arange(len(real)), real.astype(int)]
            return float(-np.log(np.clip(p, 1e-15, 1)).mean())
        return float(np.sqrt(((out["prediction"] - real) ** 2).mean()))


class _Quiet:
    """Al medir, los avisos de una predicción normal no dicen nada nuevo."""
    @staticmethod
    def warn(*args):
        pass


# -- tablas sintéticas ---------------------------------------------------------------------------

SIZES = (128, 192, 256, 320)  # filas: pocos tamaños distintos, para no llenar la memoria


def synthetic(seed, step, spec):
    """Las tablas de un paso: ``(X, y, filas de las que se aprende)``. Depende solo de lo que
    recibe, así que da igual qué proceso las haga ni en qué orden."""
    import random

    import torch
    from tabicl.prior._dataset import PriorDataset
    g = seeded(seed, step, 2)
    first = int(g.integers(2 ** 31))
    random.seed(first)
    np.random.seed(first)
    torch.manual_seed(first)
    rows, known = int(g.choice(SIZES)), float(g.choice([.3, .45, .6, .75]))
    made = PriorDataset(
        regression=not spec["classes"], batch_size=spec["batch"], batch_size_per_gp=spec["batch"],
        min_features=2, max_features=spec["columns"], max_classes=spec["classes"] or 10,
        min_seq_len=rows, max_seq_len=rows + 1, min_train_size=known, max_train_size=known,
        prior_type="graph_scm", n_jobs=1).get_batch()
    x, y, many, _, cut = [np.asarray(v) for v in made]
    return x[:, :rows, :int(many.max())].astype("f4"), y[:, :rows].astype("f4"), int(cut[0])


class TableScratch(Problem):
    """Un modelo propio, que aprende a aprender con tablas inventadas."""
    starts_trained = False

    def __init__(self, model, recipe, makers):
        net = model.module
        super().__init__(net, [n for n, _ in net.named_parameters()], recipe, model.device,
                         buffers=True)
        self.classes = getattr(net, "max_classes", 0) or 0
        self.spec = {"classes": self.classes, "columns": recipe["columns"],
                     "batch": recipe["batch"]}
        self.makers, self.checks = makers, None

    def _loss(self, x, y, cut):
        import torch
        put = lambda v: torch.from_numpy(v).to(self.device)
        x, y = put(x), put(y)
        out = self.net(x, y[:, :cut])
        if self.classes:
            return torch.nn.functional.cross_entropy(out.flatten(0, 1), y[:, cut:].long().flatten())
        return pinball(out, y[:, cut:].clamp(-20, 20))

    def loss(self, step):
        return self._loss(*self.makers.get(self.recipe["seed"], step, self.spec,
                                           self.recipe["steps"]))

    def measure(self):
        """Pérdida con unas tablas inventadas que no se usan para aprender."""
        import torch
        if self.checks is None:                      # con otra semilla: no salen al entrenar
            self.checks = [synthetic(self.recipe["seed"] + 2 ** 31, i, self.spec)
                           for i in range(6)]
        self.training(True)                          # en evaluación, la red espera otra entrada
        with torch.no_grad():
            return float(np.mean([self._loss(*c).item() for c in self.checks]))


def helpers(recipe):
    """Cuántos procesos preparan tablas: los justos, para que el equipo se pueda seguir usando."""
    import os
    return min(6, max(1, (os.cpu_count() or 2) // 3)) if recipe["steps"] > 50 else 0


class Makers:
    """Procesos que preparan tablas por adelantado. Nunca con ``fork``: en Mac se bloquea."""

    def __init__(self, count):
        self.count = count
        self.pool, self.waiting = None, {}

    def get(self, seed, step, spec, steps):
        if not self.count:
            return synthetic(seed, step, spec)
        if self.pool is None:
            import multiprocessing
            self.pool = multiprocessing.get_context("spawn").Pool(
                self.count, _start)
        for k in range(step, min(step + 3 * self.count, steps)):
            if k not in self.waiting:
                self.waiting[k] = self.pool.apply_async(_make, (seed, k, spec))
        for k in [k for k in self.waiting if k < step]:
            del self.waiting[k]
        try:
            return self.waiting.pop(step).get(120)
        except Exception as e:
            from multiprocessing import TimeoutError as Late
            if isinstance(e, Late):
                raise ModelError("The synthetic tables are not ready: there may be too much work "
                                 "on this computer.") from e
            raise

    def close(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool = None


def _start():
    """Un ayudante: un solo hilo, y se cierra si muere el proceso motor."""
    import os
    import threading
    import time

    import torch
    torch.set_num_threads(1)
    parent = os.getppid()

    def watch():
        while os.getppid() == parent:
            time.sleep(1)
        os._exit(1)
    if os.name != "nt":
        threading.Thread(target=watch, daemon=True).start()


def _make(seed, step, spec):
    return synthetic(seed, step, spec)
