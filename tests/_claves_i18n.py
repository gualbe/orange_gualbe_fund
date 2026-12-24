# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Los textos en inglés del núcleo que deben estar en ``i18n.ES`` (adaptado de green).

Son el primer argumento de ``tr``, de los mensajes y errores, de ``warn`` y de ``progress``, las
constantes que se usan como etapas y los límites de ``adapters/base.py``.
"""
import ast
import os

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "orangecontrib",
                    "orange_gualbe_fund")
LLAMADAS = {"tr", "warn", "LocalizedMessage", "LocalizedError", "ModelError", "StoreError",
            "SourceError", "Unreachable", "LoginRequired", "EngineError", "WorkerError",
            "WorkerDied", "BusyError", "WeightsError", "progress", "_say", "__init__"}

NO_SE_TRADUCEN = {"This is a photo of {}."}       # lo lee el modelo, no el usuario


def _textos(n):
    """Cadenas de una expresión: también las dos ramas de ``a if x else b``."""
    if isinstance(n, ast.Constant) and isinstance(n.value, str):
        yield n.value
    elif isinstance(n, ast.IfExp):
        yield from _textos(n.body)
        yield from _textos(n.orelse)


def claves():
    """``{texto: archivo}``."""
    out = {}
    for base, _, files in os.walk(os.path.join(RAIZ, "core")):
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            with open(os.path.join(base, f), encoding="utf-8") as fh:
                arbol = ast.parse(fh.read())
            for n in ast.walk(arbol):
                textos = []
                if isinstance(n, ast.Call) and n.args:
                    if getattr(n.func, "id", getattr(n.func, "attr", "")) in LLAMADAS:
                        textos = _textos(n.args[0])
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
