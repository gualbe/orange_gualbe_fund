# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""La receta de un entrenamiento: sus números, con qué empezar y cuánta memoria pedirá.

Los valores de partida salen de pruebas con los modelos de verdad (``assets/verificar_motor.py``).
"""
from dataclasses import dataclass

from ..i18n import LocalizedMessage
from .adapters.base import ModelError
from .catalog import IMAGE, SERIES, TABLE
from .design import COLUMNS, LORA, SCRATCH

# clave -> (mínimo, máximo, entero)
LIMITS = {"steps": (10, 200_000, True), "every": (1, 10_000, True), "patience": (0, 1000, True),
          "rate": (1e-7, .1, False), "seed": (0, 2 ** 31 - 1, True), "rank": (1, 256, True),
          "batch": (2, 512, True), "rows": (16, 8192, True), "columns": (2, 100, True),
          "horizon": (1, 512, True), "context": (16, 8192, True), "decay": (0., 1., False)}
GPU_SHARE = .4                # parte de la memoria del equipo que puede usar un entrenamiento
GB = 1 << 30


@dataclass(frozen=True)
class Shape:
    """Lo que hay que saber de los datos para proponer una receta."""
    rows: int = 0                 # filas o imágenes de entrenamiento; en series, cuántas son
    columns: int = 0
    longest: int = 0              # pasos de la serie más larga
    horizon: int = 0


def default(design, shape, seed=0):
    """Con qué empezar."""
    out = _default(design, shape, seed)
    out["every"] = max(1, min(out["every"], out["steps"] // 10))    # al menos diez medidas
    return out


def _default(design, shape, seed):
    scratch = design.mode == SCRATCH
    out = {"mode": design.mode, "seed": seed, "patience": 6, "decay": .01}
    if design.mode == LORA:
        out["rank"] = design.rank
    if design.data == TABLE:
        if scratch:
            return dict(out, steps=1500, every=100, patience=0, rate=1e-3, batch=16,
                        columns=COLUMNS)
        return dict(out, steps=120, every=10, rate=3e-4 if design.mode == LORA else 1e-4,
                    rows=min(1024, max(shape.rows, 16)))
    if design.data == SERIES:
        horizon = max(1, shape.horizon)
        context = min(512, max(64, 8 * horizon, 64 * -(-shape.longest // 64)))
        if scratch:
            patch = design.values["patch"]
            context = min(64 * patch, max(4 * patch, context))
            return dict(out, steps=3000, every=150, patience=8, rate=1e-3, batch=128,
                        horizon=horizon, context=context)
        return dict(out, steps=300, every=20, rate=1e-4, batch=32, horizon=horizon,
                    context=context)
    batch = min(32, max(2, shape.rows // 8))
    turn = max(1, shape.rows // batch)                 # pasos para ver todas las imágenes una vez
    if scratch:
        return dict(out, steps=min(20_000, max(300, 60 * turn)), every=max(10, 2 * turn),
                    patience=10, rate=1e-3, batch=batch, decay=.05)
    return dict(out, steps=min(3000, max(60, 10 * turn)), every=max(5, turn // 2),
                rate=3e-4 if design.mode == LORA else 3e-5, batch=batch)


def check(recipe):
    """La receta, comprobada. ``ModelError`` si algo se sale de lo razonable."""
    for key, value in recipe.items():
        if key == "mode":
            continue
        low, high, whole = LIMITS[key]
        if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)) \
                or not low <= value <= high:
            raise ModelError("The value of {} is not valid: it has to be between {} and {}.", key,
                             low, high)
    return recipe


def memory(design, recipe, parameters):
    """Bytes de la GPU que hacen falta, por lo alto.

    ``parameters``: los del modelo entero. Los números salen de medir entrenamientos reales; crecen
    con los pesos y con lo que se calcula en cada paso.
    """
    weights = 4 * parameters
    if design.data == TABLE:
        cells = recipe.get("rows", 320 * recipe.get("batch", 1)) * recipe.get("columns", COLUMNS)
        work = cells * (4e4 if design.mode == SCRATCH else 1.6e5)
    elif design.data == SERIES:
        work = recipe["batch"] * recipe["context"] * 3e4
    else:
        side = design.values.get("size", 224) if design.mode == SCRATCH else 224
        work = recipe["batch"] * side * side * (900 if design.mode == SCRATCH else 1500)
    return int(.4 * GB + 4 * weights + work)


def fits(design, recipe, parameters, total):
    """``None``, o el mensaje de que no cabe. ``total``: memoria del equipo, o ``None``."""
    need = memory(design, recipe, parameters)
    if total is not None and need > GPU_SHARE * total:
        return LocalizedMessage(
            "This training needs about {} GB of memory, and on this computer it can use {}. Use less "
            "data at each step, or a smaller model.", round(need / GB, 1),
            round(GPU_SHARE * total / GB, 1))
    return None


NAMES = {"steps": "Steps", "rate": "Learning rate", "batch": "Batch size", "rows": "Rows per step",
         "context": "Steps it looks back at", "every": "Measure every", "patience": "Patience"}


def shown(design):
    """Los números que se pueden cambiar en la ventana, en orden."""
    size = {TABLE: "batch" if design.mode == SCRATCH else "rows", IMAGE: "batch"}.get(
        design.data, "batch")
    return ["steps", "rate", size] + (["context"] if design.data == SERIES else []) + [
        "every", "patience"]
