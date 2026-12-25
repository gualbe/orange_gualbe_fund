# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Si un modelo entrenado aquí ya vio unos datos (``core.seen``), para los objetos de Orange."""
import numpy as np

from . import runtime
from .core import seen
from .core.adapters.base import ModelError
from .i18n import LocalizedMessage


def texts(var, x):
    """Los valores de una categoría, por su nombre; los números, tal cual."""
    if not var.is_discrete:
        return x
    names = np.array(list(var.values) + [""], dtype=object)
    return names[np.where(np.isnan(x), len(var.values), np.nan_to_num(x)).astype(int)]


def columns(attributes, x):
    """``[(nombre, valores)]`` de una matriz con una columna por variable."""
    return [(a.name, texts(a, x[:, j])) for j, a in enumerate(attributes)]


def applies(ref):
    """Si un modelo, o alguno de los que sale, aprendió de datos del usuario."""
    store, todo, done = runtime.models().store, [ref.version], set()
    while todo:
        v = todo.pop()
        if v is None or v in done:
            continue
        done.add(v)
        try:
            m = store.get(v)
        except Exception:  # pylint: disable=broad-except
            continue                                  # sin él no se puede predecir: ya lo dirá otro
        if seen.trained(m):
            return True
        todo += [m["parent"], m["base"]]
    return False


def of_table(ref, attributes, x):
    if not len(x) or not applies(ref):
        return seen.Seen()
    return _check(ref, seen.Rows("table", columns(attributes, x)))


def of_images(ref, files):
    from . import images
    files = [f for f in files if f is not None]
    if not files or not applies(ref):
        return seen.Seen()
    return _check(ref, seen.Rows("image", images.digests(files)))


def of_series(ref, values):
    """``values``: ``[(serie, sitios que se pronostican)]``."""
    if not values or not applies(ref):
        return seen.Seen()
    return _check(ref, seen.Rows("series", values))


def _check(ref, rows):
    return seen.check(runtime.models().store, ref.version, rows)


def after(values):
    """Lo que hay que mirar para pronosticar lo que sigue a unas series."""
    return [(y, [len(y)]) for y in values]


def message(ref, found, steps=False):
    """Lo que hay que decir, o ``None``."""
    if found.verdict == seen.YES:
        return LocalizedMessage(
            "{} learnt from {} of the {} steps to forecast here: any measure with them looks better "
            "than it is. Use the Held-out Data of Model Trainer." if steps else
            "{} learnt from {} of these {} rows: any measure with them looks better than it is. Use "
            "the Held-out Data of Model Trainer.", ref.name, found.rows, found.total)
    if found.verdict == seen.UNKNOWN:
        return LocalizedMessage(
            "It is not possible to know whether {} learnt from these rows: many are repeated, or "
            "columns are missing. To measure it, use the Held-out Data of Model Trainer.", ref.name)
    return None


def refuse(ref, found, steps=False):
    """Falla si se iba a predecir algo que el modelo ya vio: quien lo mida no puede saberlo."""
    if found.verdict == seen.YES:
        said = message(ref, found, steps)
        raise ModelError(said.key, *said.fmt)
    said = message(ref, found, steps)
    if said is not None:
        runtime.tell([said])
