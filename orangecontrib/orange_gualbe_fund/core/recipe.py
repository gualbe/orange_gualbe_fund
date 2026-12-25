# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""La receta de un entrenamiento: sus números, con qué empezar y cuánta memoria pedirá.

Los valores de partida salen de pruebas con los modelos de verdad (``assets/verificar_motor.py``).
"""
import math
from dataclasses import dataclass

from ..i18n import LocalizedMessage
from .adapters.base import ModelError
from .catalog import IMAGE, SERIES, TABLE
from .design import COLUMNS, LAST, LORA, PIECES, SCRATCH

# clave -> (mínimo, máximo, entero)
LIMITS = {"steps": (10, 200_000, True), "every": (1, 10_000, True), "patience": (0, 1000, True),
          "rate": (1e-7, .1, False), "seed": (0, 2 ** 31 - 1, True), "rank": (1, 256, True),
          "batch": (2, 512, True), "rows": (16, 8192, True), "columns": (2, 100, True),
          "horizon": (1, 512, True), "context": (16, 8192, True), "decay": (0., 1., False)}
GPU_SHARE = .4                # parte de la memoria del equipo que puede usar un entrenamiento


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
            context = min(PIECES * patch, max(4 * patch, context))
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


def _cells(design, recipe):
    """Celdas de las tablas de cada paso."""
    if design.mode == SCRATCH:
        return 320 * recipe["batch"] * recipe.get("columns", COLUMNS)
    return recipe["rows"] * recipe.get("columns", COLUMNS)


def _pixels(design, recipe):
    side = design.values["size"] if design.mode == SCRATCH else 224
    return recipe["batch"] * side * side


def _pieces(design, recipe):
    """Transformer de imágenes: ``(comparar los trozos, guardar cada capa, reserva)``, en bytes.

    Cada trozo se compara con todos: con la imagen el doble de grande, o trozos la mitad de
    pequeños, eso ocupa 16 veces más. En la GPU de Apple, PyTorch reserva la memoria de 32 en
    32 MB para lo que pasa de 1 MB, y de giga en giga para lo que pasa de 10.
    """
    v, batch = design.values, recipe["batch"]
    many = (v["size"] // v["patch"]) ** 2 + 1
    compare, layer = 4 * batch * v["heads"] * many ** 2, 4 * batch * many * v["width"]
    biggest = max(compare, 4 * layer, 12 * batch * v["size"] ** 2, 16 * v["width"] ** 2)
    return compare, layer * v["layers"], (2 ** 25 if biggest > 9e5 else 0) + (
        2 ** 30 if biggest > 9e6 else 0)


def _strands(design, recipe):
    """Series desde cero: ``(guardar cada capa, comparar unas series con otras, reserva)``, en
    bytes. Cada serie se compara con las demás del lote: con el doble de series, eso ocupa 4 veces
    más. La reserva es la de ``_pieces``: la puede pedir una sola matriz, también al validar, que
    va siempre de 64 en 64 series."""
    v, batch = design.values, recipe["batch"]
    many = min(recipe["context"] / v["patch"], PIECES) + 1 + math.ceil(
        recipe.get("horizon", 1) / v["patch"])
    layer, mutual = 4 * batch * many * v["width"], 4 * batch ** 2 * many * v["heads"]
    check = max(1, 64 / batch)                       # cuántas veces más series que al aprender
    biggest = max(4 * layer * check, mutual * check ** 2)
    return layer * v["layers"], mutual * v["layers"], 2 ** 30 if biggest >= 10 * 2 ** 20 else 0


def memory(design, recipe, parameters):
    """Bytes de la GPU que hacen falta, por lo alto.

    ``parameters``: los del modelo entero. Al ajustar tablas, ``recipe["columns"]`` son las de los
    datos. Los números salen de medir entrenamientos de todos los tipos y tamaños en un Apple M4
    Max: crecen con los pesos y con lo que se calcula en cada paso.
    """
    if design.data == TABLE:
        work = _cells(design, recipe)
        if design.mode == SCRATCH:
            v = design.values
            work *= 50 * v["width"] * (v["columns"] + v["rows"] + v["context"])
            return int(1.75e9 + 16 * parameters + work)
        # cada fila se compara con las demás
        work = 1.5e5 * (work + 4 * recipe["rows"]) + 600 * recipe["rows"] ** 2
        # al validar entran hasta 7.000 filas, por pocas que haya en cada paso
        check = 1.3e9 + 2.3e7 * recipe.get("columns", COLUMNS)
        return int(max(check, 1.4e9 + .13 * work if design.mode == LAST
                       else 1.75e9 + 16 * parameters + work))
    if design.data == SERIES and design.mode == SCRATCH:
        layers, mutual, heap = _strands(design, recipe)
        return int(1.5e8 + 16 * parameters + 30 * layers + 4.5 * mutual + heap)
    if design.data == SERIES:
        size, work = parameters / 2.8e7, recipe["batch"] * recipe["context"]
        # la reserva de ``_pieces``, por lo que aprende o por las 64 series de cada validación
        heap = 2 ** 30 if max(1.6 * work, 64 * recipe["context"]) * size ** .28 > 3.3e4 else 0
        work = 2.9e4 * work * size ** .7 + 22 * work * recipe["batch"] * size ** .5
        return int(1.2e8 + 4 * parameters + (.25 if design.mode == LAST else 1) * work + heap)
    if design.kind == "transformer":
        compare, layers, heap = _pieces(design, recipe)
        return int(2e7 + 16 * parameters + 3 * compare + 28 * layers + heap)
    work = _pixels(design, recipe) * (900 if design.mode == SCRATCH else 1500)
    return int(1.2e9 + 16 * parameters + work)


def seconds(design, recipe, parameters, steps):
    """Lo que tardan ``steps`` pasos con la GPU de un Apple M4 Max. En otro equipo hay que
    corregirlo: ``trainer.pace``."""
    scratch, start = design.mode == SCRATCH, 2
    if design.data == TABLE:
        if scratch:                                  # inventar las tablas es casi todo
            start = 8
            step = 1.3e-6 * _cells(design, recipe) * (1 + 2.35e-7 * parameters)
        else:
            step = .005 + recipe["rows"] * (1.35e-4 + 1e-5 * recipe.get("columns", COLUMNS))
    elif design.data == SERIES:
        context = min(recipe["context"], PIECES * design.values["patch"]) if scratch \
            else recipe["context"]
        work = parameters * recipe["batch"] * context
        step = .007 + 7.4e-14 * work if scratch else .018 + 2.1e-14 * work
    else:
        work = _pixels(design, recipe)
        if design.kind == "convolution":
            step = .001 + 4e-8 * work
        elif scratch:
            v, (compare, layers, _) = design.values, _pieces(design, recipe)
            start = .45
            step = .0023 + (1.43e-12 * v["width"] + 3.1e-10) * layers + (
                2.6e-11 * compare * v["layers"])
        else:
            start, step = 1.5, .008 + 3.4e-15 * parameters * work
    if design.mode == LAST:
        step /= 2
    return start + step * (steps + 3 * steps / recipe["every"])


def with_columns(design, recipe, columns):
    """La receta para calcular lo que ocupa y lo que tarda: al ajustar tablas dependen de cuántas
    columnas tienen los datos, que no forman parte de ella."""
    return {**recipe, "columns": columns} if columns and design.data == TABLE \
        and design.mode != SCRATCH else recipe


def shrink(design, recipe, parameters, total, columns=0):
    """La receta con menos datos en cada paso, si con los de siempre no cabe en este equipo."""
    key = "rows" if design.data == TABLE and design.mode != SCRATCH else "batch"
    out, low = dict(recipe), max(LIMITS[key][0], 64 if key == "rows" else 2)
    while out[key] // 2 >= low and fits(design, with_columns(design, out, columns), parameters,
                                        total) is not None:
        out[key] //= 2
    return out


def fits(design, recipe, parameters, total):
    """``None``, o el mensaje de que no cabe. ``total``: memoria del equipo, o ``None``."""
    need = memory(design, recipe, parameters)
    if total is not None and need > GPU_SHARE * total:
        return LocalizedMessage(
            "This training needs about {} GB of memory, and on this computer it can use {}. Use less "
            "data at each step, or a smaller model.", round(need / 1e9, 1),
            round(GPU_SHARE * total / 1e9, 1))
    return None


NAMES = {"steps": "Steps", "rate": "Learning rate", "batch": "Batch size", "rows": "Rows per step",
         "context": "Steps it looks back at", "every": "Measure every", "patience": "Patience"}


def shown(design):
    """Los números que se pueden cambiar en la ventana, en orden."""
    size = {TABLE: "batch" if design.mode == SCRATCH else "rows", IMAGE: "batch"}.get(
        design.data, "batch")
    return ["steps", "rate", size] + (["context"] if design.data == SERIES else []) + [
        "every", "patience"]
