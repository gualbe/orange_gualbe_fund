# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Entrenamientos que se pueden parar en cualquier momento y seguir como si nada.

Cada entrenamiento tiene su carpeta, que se llama como la huella de todo lo que decide su
resultado: el modelo, la receta, la semilla y los datos. Los mismos datos con los mismos ajustes
encuentran así su entrenamiento a medias, y con otros no se mezclan.

    job.json              qué se entrena (nunca los datos)
    point-<paso>.*        puntos guardados: los dos últimos
    best-<paso>.*         los pesos del mejor momento
    lock                  cerrojo de quien lo está entrenando
    out/                  los ficheros del modelo, al acabar

El azar de cada paso sale solo de la semilla y del número de paso. Por eso un punto no guarda
generadores, y seguir desde él da los mismos números que no haber parado.

Este módulo no conoce PyTorch: ``run`` recibe un problema que sabe dar un paso, medirse, y dar y
recuperar su estado como matrices.
"""
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import time
from dataclasses import dataclass, field

from . import files as fs
from . import safetensors
from .adapters.base import ModelError
from .cancel import Cancelled

SAVE_EVERY = 60               # segundos entre puntos: lo más que se pierde en un apagón
KEEP = 2
MIN_GAIN = 1e-4               # mejora relativa que cuenta
_KEY = re.compile(r"[0-9a-f]{32}\Z")
STEPS, PATIENCE, UNSTABLE, ASKED = "steps", "patience", "unstable", "asked"


def key_of(*parts):
    """Nombre de un entrenamiento: la huella de todo lo que decide su resultado."""
    text = json.dumps(parts, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def _sync(f):
    """Que esté de verdad en el disco: en Mac, ``fsync`` lo deja en la memoria del propio disco."""
    f.flush()
    try:
        import fcntl
        fcntl.fcntl(f.fileno(), fcntl.F_FULLFSYNC)
    except (ImportError, AttributeError, OSError):
        os.fsync(f.fileno())


class Points:
    """Los puntos guardados de un entrenamiento. Escribir uno nunca toca los anteriores."""

    def __init__(self, folder):
        self.folder = folder

    def _path(self, name):
        return os.path.join(self.folder, name)

    def write(self, name, arrays, state):
        """Las matrices y después su ficha, con la huella: sin ficha, no hay punto."""
        path, partial = self._path(name + ".safetensors"), self._path(".tmp-" + name)
        os.makedirs(self.folder, exist_ok=True)      # aquí: leer no debe crear nada
        try:
            with open(partial, "wb") as f:
                size = safetensors.write(f, arrays)
                _sync(f)
            digest = fs.sha256_file(partial)
            os.replace(partial, path)
        except BaseException:
            _remove(partial)
            raise
        fs.write_json(self._path(name + ".json"), dict(state, size=size, sha256=digest))

    def read(self, name):
        """``(matrices, ficha)``, o ``None`` si no está entero."""
        try:
            state = fs.read_json(self._path(name + ".json"))
            path = self._path(name + ".safetensors")
            if os.path.getsize(path) != state["size"] or fs.sha256_file(path) != state["sha256"]:
                return None
            return safetensors.load(path)[0], state
        except (OSError, ValueError, KeyError, TypeError, safetensors.WeightsError):
            return None

    def names(self, kind="point"):
        """Del más nuevo al más antiguo."""
        found = [re.match(r"%s-(\d+)\.json\Z" % kind, n) for n in _names(self.folder)]
        return ["%s-%d" % (kind, n) for n in sorted((int(f.group(1)) for f in found if f),
                                                    reverse=True)]

    def peek(self):
        """La ficha del último punto, sin leer sus matrices: para enseñar por dónde va."""
        for name in self.names():
            try:
                return fs.read_json(self._path(name + ".json"))
            except (OSError, ValueError):
                continue
        return None

    def load(self):
        """``(matrices, mejores pesos, ficha)`` del último punto que esté entero, o ``None``."""
        for name in self.names():
            found = self.read(name)
            if found is None:
                continue
            best = self.read("best-%d" % found[1]["best"])
            if best is not None:
                return found[0], best[0], found[1]
        return None

    def save(self, arrays, state):
        self.write("point-%d" % state["step"], arrays, state)
        self.tidy()

    def tidy(self):
        """Quita lo que ya no hace falta para seguir."""
        kept = self.names()[:KEEP]
        best = set()
        for name in kept:
            try:
                best.add("best-%d" % fs.read_json(self._path(name + ".json"))["best"])
            except (OSError, ValueError, KeyError):
                pass
        for n in _names(self.folder):
            stem = n.rsplit(".", 1)[0]
            if n.startswith(".tmp-") or stem.startswith("point-") and stem not in kept \
                    or stem.startswith("best-") and stem not in best:
                _remove(self._path(n))


# -- el bucle ------------------------------------------------------------------------------------

def rate(step, steps, warmup=.05):
    """Parte del ritmo de aprendizaje en cada paso: sube al principio y baja en coseno."""
    start = max(1, int(warmup * steps))
    if step < start:
        return (step + 1) / start
    return .02 + .49 * (1 + math.cos(math.pi * (step - start) / max(1, steps - start)))


@dataclass
class Result:
    history: list                 # una fila por medida: {"step", "loss", "value", "seconds"}
    best: int                     # el paso cuyos pesos se quedan
    step: int                     # pasos dados
    why: str                      # por qué ha acabado
    seconds: float                # de cálculo, sin contar las pausas


def run(problem, recipe, points, ctx, finish=False):
    """Entrena hasta acabar, o hasta que pidan parar: entonces guarda un punto y lanza
    ``Cancelled``. Llamarla otra vez sigue desde el último punto.

    ``problem``: ``step(k, parte)`` da el paso ``k`` y devuelve la pérdida; ``measure()``, el error
    con los datos de validación (cuanto más bajo, mejor); ``state()`` y ``restore(matrices)``, todo
    lo que hace falta para seguir; ``weights()`` y ``use(matrices)``, los pesos que se aprenden.
    ``finish``: no entrenar más y quedarse con lo mejor que haya.
    """
    total, every, patience = recipe["steps"], recipe["every"], recipe["patience"]
    found = points.load()
    if found is None:
        state = {"step": 0, "best": 0, "history": [], "sum": 0., "count": 0, "bad": 0,
                 "seconds": 0., "why": "", "gpu_bytes": 0}
        best = problem.weights()
    else:
        arrays, best, state = found
        problem.restore(arrays)
    gpu = ctx.memory(state.get("gpu_bytes", 0))      # el máximo cuenta también lo de antes
    state = {k: state[k] for k in ("step", "best", "history", "sum", "count", "bad", "seconds",
                                   "why")}
    state["gpu_bytes"] = gpu
    start, before = time.monotonic(), state["seconds"]
    times, weighing = [], [0.]
    written = {state["best"]} if found is not None else set()
    saved = [time.monotonic(), None]                 # cuándo, y por qué no se pudo

    def save():
        state["seconds"] = before + time.monotonic() - start
        state["gpu_bytes"] = ctx.memory()
        saved[0] = time.monotonic()
        try:
            if state["best"] not in written:
                points.write("best-%d" % state["best"], best, {"best": state["best"]})
                written.add(state["best"])
            points.save(problem.state(), state)
            saved[1] = None
        except OSError as e:                         # disco lleno: sigue valiendo el anterior
            saved[1] = e
            ctx.warn("The progress could not be saved ({}). The training goes on and will try "
                     "again.", e.strerror or type(e).__name__)

    def measure():
        nonlocal best
        t = time.monotonic()
        value = problem.measure()
        weighing[0] = time.monotonic() - t
        rows = state["history"]
        low = min((r["value"] for r in rows if r["value"] is not None), default=None)
        ok = value is not None and math.isfinite(value)
        rows.append({"step": state["step"], "value": value if ok else None,
                     "loss": state["sum"] / state["count"] if state["count"] else None,
                     "seconds": before + time.monotonic() - start})
        state["sum"], state["count"] = 0., 0
        if ok and (low is None or value < low - MIN_GAIN * abs(low)):
            state["best"], state["bad"] = state["step"], 0
            best = problem.weights()
        elif state["step"]:
            state["bad"] += 1
            if patience and state["bad"] >= patience:
                state["why"] = PATIENCE
        tell()

    def tell():
        left = None
        if len(times) >= 5:
            ahead = total - state["step"]
            left = ahead * statistics.median(times[-50:]) + ahead / every * weighing[0]
        ctx.event({"step": state["step"], "steps": total, "best": state["best"],
                   "history": state["history"], "left": left,
                   "seconds": before + time.monotonic() - start,
                   "rate": 1 / statistics.median(times[-50:]) if times else None})

    if not state["history"]:
        measure()
        if state["history"][0]["value"] is None and problem.starts_trained:
            raise ModelError("The model cannot be measured with the validation data before "
                             "training it.")
    else:
        tell()
    told = time.monotonic()
    while state["step"] < total and not state["why"] and not finish:
        if ctx.stopping:
            save()
            if saved[1] is not None:
                point = points.peek()
                raise ModelError("The training has stopped, but its progress could not be saved "
                                 "({}). It will go on from step {}.",
                                 saved[1].strerror or type(saved[1]).__name__,
                                 point["step"] if point else 0)
            raise Cancelled()
        t = time.monotonic()
        loss = problem.step(state["step"], rate(state["step"], total))
        state["step"] += 1
        if loss is not None:                         # un lote sin nada que enseñar no cuenta
            state["sum"] += loss
            state["count"] += 1
            if not math.isfinite(loss):
                state["why"] = UNSTABLE
                state["sum"], state["count"] = 0., 0
                break
        times.append(time.monotonic() - t)
        if state["step"] % every == 0 or state["step"] == total:
            measure()
        ctx.progress("Training…", state["step"], total)
        if time.monotonic() - told > .5:
            told = time.monotonic()
            tell()
        if time.monotonic() - saved[0] > SAVE_EVERY:
            save()
    if state["why"] == UNSTABLE:
        if not state["best"]:
            raise ModelError("The training became unstable at step {}: try a lower learning rate.",
                             state["step"])
        ctx.warn("The training became unstable at step {}: it keeps the best model from before.",
                 state["step"])
    why = state["why"] or (ASKED if state["step"] < total else STEPS)
    if not finish and why != UNSTABLE:
        save()                                       # si falla lo que queda, no se repite todo
    problem.use(best)
    tell()
    return Result(state["history"], state["best"], state["step"], why,
                  before + time.monotonic() - start)


# -- la carpeta de cada uno ----------------------------------------------------------------------

@dataclass(frozen=True)
class Job:
    key: str
    info: dict                    # lo que se entrena, para enseñarlo y volver a sus ajustes
    running: bool
    who: str = ""                 # el programa que lo está entrenando
    step: int = 0
    steps: int = 0
    seconds: float = 0.
    bytes: int = 0
    when: float = 0.              # la última vez que se guardó algo
    point: dict = field(default=None, repr=False)


class Trainings:
    """Los entrenamientos sin acabar de un almacén."""

    def __init__(self, root):
        self.root = os.path.join(root, "trainings")

    def folder(self, key):
        if not _KEY.match(key):
            raise ValueError(key)
        return os.path.join(self.root, key)

    def begin(self, key, info):
        folder = self.folder(key)
        os.makedirs(folder, exist_ok=True)
        if not os.path.exists(os.path.join(folder, "job.json")):
            fs.write_json(os.path.join(folder, "job.json"), info)
        return folder

    def get(self, key):
        """``Job``, o ``None`` si no hay ninguno que se llame así."""
        folder = self.folder(key)
        try:
            info = fs.read_json(os.path.join(folder, "job.json"))
            if not isinstance(info, dict):
                return None
        except (OSError, ValueError):
            return None
        point, who = Points(folder).peek() or {}, ""
        running = fs.is_locked(os.path.join(folder, "lock"))
        if running:
            try:
                with open(os.path.join(folder, "who"), encoding="utf-8") as f:
                    who = f.read(60)
            except (OSError, ValueError):
                pass
        paths = [os.path.join(d, n) for d, _, names in os.walk(folder) for n in names]
        sizes = [_stat(p) for p in paths]
        recipe = info.get("recipe") if isinstance(info.get("recipe"), dict) else {}
        return Job(key, info, running, who, point.get("step", 0), recipe.get("steps", 0),
                   point.get("seconds", 0.), sum(s for s, _ in sizes),
                   max((t for _, t in sizes), default=0.), point or None)

    def all(self):
        jobs = [self.get(n) for n in _names(self.root) if _KEY.match(n)]
        return sorted((j for j in jobs if j is not None), key=lambda j: -j.when)

    def remove(self, key):
        """Borra un entrenamiento a medias. Devuelve los bytes recuperados."""
        job, folder = self.get(key), self.folder(key)
        if job is not None and job.running:
            raise ModelError("This training is running now{}: pause it first.",
                             " (%s)" % job.who if job.who else "")
        shutil.rmtree(folder, ignore_errors=True)
        return job.bytes if job is not None else 0

    def needs(self, version):
        """Los entrenamientos a medias que salen de una versión."""
        return [j for j in self.all() if version in (j.info.get("base"), j.info.get("parent"))]


def _names(folder):
    try:
        return sorted(os.listdir(folder))
    except (FileNotFoundError, NotADirectoryError):  # otro hilo puede estar borrándola
        return []


def _stat(path):
    try:
        s = os.stat(path)
        return s.st_size, s.st_mtime
    except OSError:
        return 0, 0.


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass
