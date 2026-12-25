# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Los textos en inglés que deben estar en ``i18n.ES`` (adaptado de green).

En los widgets muchos textos van en tablas (columnas, opciones): se recoge toda cadena que parezca
un texto y se quita lo que no se traduce. En el resto del add-on:
son el primer argumento de ``tr``, de los mensajes y errores, de ``warn`` y de ``progress``, las
constantes que se usan como etapas y los límites de ``adapters/base.py``.
"""
import ast
import os
import re

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "orangecontrib",
                    "orange_gualbe_fund")
LLAMADAS = {"tr", "warn", "LocalizedMessage", "LocalizedError", "ModelError", "StoreError",
            "SourceError", "TooMany", "Unreachable", "LoginRequired", "EngineError", "WorkerError",
            "WorkerDied", "TooFewRows", "BusyError", "WeightsError", "progress", "_say", "__init__"}

NO_SE_TRADUCEN = {"LoRA", "This is a photo of {}.",       # lo lee el modelo, no el usuario
                  "Sans Serif", "WORLD", " MB", " GB", " B", " M", " kB", " ms", "Foundation models",
                  "p < ", "p = ", " (GPU)", " (%s)"}
SIGLAS = {"AUC", "MCC", "F1", "sMAPE", "R²", "RMSE"}
FIJOS = {"_SPANISH", "name", "description", "icon", "keywords", "priority", "__all__"}   # no se traducen


def _textos(n):
    """Cadenas de una expresión: también las dos ramas de ``a if x else b``."""
    if isinstance(n, ast.Constant) and isinstance(n.value, str):
        yield n.value
    elif isinstance(n, ast.IfExp):
        yield from _textos(n.body)
        yield from _textos(n.orelse)


def _llamada(n):
    return getattr(n.func, "id", getattr(n.func, "attr", ""))


def _parece_texto(s):
    limpio = s.strip().replace("<b>", "")
    return len(limpio) > 1 and (
        limpio[0].isupper() or limpio[0] in "(■" and (" " in limpio or limpio[-1] == ")")
        or limpio[0] in "{1234567890" and len(re.sub("[^a-z]", "", limpio)) > 1
        or " " in limpio and limpio[0].isalpha()) and not s.startswith("<")


def _de_widget(arbol):
    fuera = set()
    for n in ast.walk(arbol):
        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.Module)) and ast.get_docstring(n):
            fuera.add(n.body[0].value)
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in FIJOS:
            fuera.update(ast.walk(n.value))
        if isinstance(n, ast.Call) and _llamada(n) in (
                "Input", "MultiInput", "Output", "ContinuousVariable", "DiscreteVariable", "StringVariable",
                "TimeVariable", "getattr", "setattr", "hasattr"):
            fuera.update(ast.walk(n))
        if isinstance(n, ast.JoinedStr):
            fuera.update(ast.walk(n))
    for n in ast.walk(arbol):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n not in fuera \
                and _parece_texto(n.value) and n.value not in NO_SE_TRADUCEN:
            yield n.value


def claves():
    """``{texto: archivo}``."""
    out = {t: "trial.py" for t in ("Accuracy", "Log loss", "RMSE", "R²", "Relative error (MASE)",
                                   "Mean error (MAE)")}
    # tablas de nombres que están fuera de los widgets
    from orangecontrib.orange_gualbe_fund import references, scores
    from orangecontrib.orange_gualbe_fund.core import lineage
    out.update((t, "scores.py") for t, _ in scores.METRICS.values() if t not in SIGLAS)
    out.update((t, "references.py") for t in references.supervised(True)
               + references.supervised(False) + references.forecasting(True)
               + [references.TREES, references.SIMPLE_SMOOTHING]
               if t != references.CATBOOST)
    out.update((t, "lineage.py") for f in lineage._FIELDS for t in f[:2])
    out.update((g, "lineage.py") for g, _ in lineage._NESTED)
    from orangecontrib.orange_gualbe_fund.core import design, recipe
    for tipo in design.KINDS.values():
        d = design.Design.new(tipo.key)
        otras = [design.Design.new(tipo.key, task=t) for t in tipo.tasks] if d.task else []
        out.update((t, "design.py") for t in [tipo.name] + [f.name for f in tipo.fields] + [
            t for x in [d] + otras for b in x.blocks() for t in (b.name, b.does)])
    out.update((t, "design.py") for b in (design._LORA, design._LAST) for t in (b.name, b.does)
               + tuple(f.name for f in b.fields))
    base = design.Design("x", design.LORA, base=object()).blocks()[0]
    out.update((t, "design.py") for t in (base.name, base.does))
    out.update((t, "recipe.py") for t in recipe.NAMES.values())
    out["Saved options not recognised, set to their default value: {}"] = "_i18n_qt.py"
    for base, _, files in os.walk(RAIZ):
        if "_help" in base:
            continue
        for f in sorted(files):
            if not f.endswith(".py") or f in ("i18n.py", "i18n_es.py", "_i18n_qt.py") \
                    or f == "__init__.py" and not base.endswith("adapters"):
                continue
            with open(os.path.join(base, f), encoding="utf-8") as fh:
                arbol = ast.parse(fh.read())
            if os.path.basename(base) == "widgets":
                for t in _de_widget(arbol):
                    out.setdefault(t, f)
                continue
            for n in ast.walk(arbol):
                textos = []
                if isinstance(n, ast.Call) and n.args:
                    if getattr(n.func, "id", getattr(n.func, "attr", "")) in LLAMADAS:
                        textos = _textos(n.args[0])
                elif isinstance(n, ast.For) and isinstance(n.iter, ast.Tuple):     # avisos en tabla
                    textos = [t for e in n.iter.elts if isinstance(e, ast.Tuple)
                              for v in e.elts for t in _textos(v) if t.endswith((".", "…"))]
                elif isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple):
                    textos = _textos(n.value.elts[0])          # (texto, argumentos)
                elif isinstance(n, (ast.Assign, ast.Tuple)):
                    valores = n.elts if isinstance(n, ast.Tuple) else [n.value]
                    textos = [t for v in valores for t in _textos(v)
                              if " " in t and t[0].isupper() and t.endswith((".", "…"))]
                for t in textos:
                    if (" " in t.strip() or t.endswith((".", "…"))) and t not in NO_SE_TRADUCEN:
                        out.setdefault(t, f)
    return out


if __name__ == "__main__":
    for clave, archivo in claves().items():
        print(archivo, repr(clave))
