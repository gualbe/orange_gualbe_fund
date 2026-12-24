# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""El almacén y el proceso motor que comparten todos los widgets y modelos de esta sesión.

Los ``Learner`` y los modelos guardados no los llevan dentro: los piden aquí al calcular, y así
se pueden copiar, guardar y usar desde varios hilos sin cargar el modelo más de una vez.
"""
import threading

from . import api

_lock = threading.Lock()
_state = {"models": None}


def models():
    with _lock:
        if _state["models"] is None:
            _state["models"] = api.Models()
        return _state["models"]


def use(value):
    """Cambia el que se usa (para los tests). Devuelve el que había."""
    with _lock:
        old, _state["models"] = _state["models"], value
        return old


# -- parar y avisar desde dentro de un Learner ------------------------------------------------
# Orange llama a los modelos sin decirles cómo parar ni a quién contar cómo van. Quien los usa en
# un hilo suyo se lo dice aquí, y solo vale para ese hilo.

_here = threading.local()


class listening:
    """``with listening(progress, should_stop) as heard:`` y en ``heard.warnings``, los avisos."""

    def __init__(self, progress=None, should_stop=None):
        self.progress, self.should_stop, self.warnings = progress, should_stop, []

    def __enter__(self):
        self.before = getattr(_here, "listener", None)
        _here.listener = self
        return self

    def __exit__(self, *exc):
        _here.listener = self.before

    def hear(self, warnings):
        # el mismo aviso con otras cifras (una por partición) se cuenta una vez
        self.warnings += [w for w in warnings if w.key not in {x.key for x in self.warnings}]


def hooks():
    """``{"progress", "should_stop"}`` para una petición hecha en este hilo."""
    who = getattr(_here, "listener", None)
    return {} if who is None else {"progress": who.progress, "should_stop": who.should_stop}


def tell(warnings):
    who = getattr(_here, "listener", None)
    if who is not None:
        who.hear(warnings)


def require(ref):
    """Falla, diciendo cómo arreglarlo, si a un modelo guardado le falta aquí el motor o sus pesos."""
    here = models()
    if here.engine.problem is None and here.engine.status() != api.READY:
        raise api.ModelError("The engine that runs the models is not ready: install it or repair it "
                             "in Model Explorer.")
    try:
        here.store.get(ref.version)
    except api.StoreError as e:
        raise api.ModelError("{} is not on this computer: get it in Model Explorer.",
                             ref.name) from e
