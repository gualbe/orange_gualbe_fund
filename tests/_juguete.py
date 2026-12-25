# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Un entrenamiento de juguete, solo con numpy: una recta que se aprende por pasos.

Lo usan los tests dentro de su proceso y, copiado entre las bibliotecas falsas, dentro del proceso
motor de verdad (``CODIGO``).
"""
import json
import os
import time

import numpy as np


class Juguete:
    """Mínimos cuadrados con lotes al azar e inercia. ``parte_de``: pesos con los que empieza."""
    params = {}

    def __init__(self, x, y, xv, yv, recipe, parte_de=None, tarda=0, rompe=None):
        self.x, self.y, self.xv, self.yv, self.recipe = x, y, xv, yv, recipe
        self.starts_trained = parte_de is not None
        self.w = np.zeros(x.shape[1]) if parte_de is None else np.array(parte_de, dtype=float)
        self.m, self.tarda, self.rompe, self.pasos = np.zeros_like(self.w), tarda, rompe, []

    def step(self, k, part):
        time.sleep(self.tarda)
        self.pasos.append(k)
        if self.rompe == k:
            return float("nan")
        some = np.random.default_rng([self.recipe["seed"], k]).integers(0, len(self.y), 8)
        error = self.x[some] @ self.w - self.y[some]
        self.m = .9 * self.m + self.x[some].T @ error / 8
        self.w = self.w - self.recipe["rate"] * part * self.m
        return float((error ** 2).mean())

    def measure(self):
        return float(((self.xv @ self.w - self.yv) ** 2).mean())

    def training(self, on):
        pass

    def weights(self):
        return {"w": self.w.copy()}

    def use(self, a):
        self.w = np.array(a["w"])

    def state(self):
        return {"w": self.w.copy(), "m": self.m.copy()}

    def restore(self, a):
        self.w, self.m = np.array(a["w"]), np.array(a["m"])


def datos(n=60, ruido=.1, semilla=0):
    g = np.random.default_rng(semilla)
    x = g.normal(size=(n, 3))
    return x, x @ [1., -2., .5] + ruido * g.normal(size=n)


def parchea(adaptador, escribe):
    """Pone el juguete en lugar de una familia, dentro del proceso motor."""
    def load(self, folder, delta, options, part, device, ctx):
        return type("Red", (), {"module": None, "delta": delta})()

    def create(self, config, part, device):
        return type("Red", (), {"module": None, "delta": None})()

    def fit(self, net, delta, recipe, params, a, ctx):
        nuevo = params["model"] is None
        empieza = None if nuevo else [0., 0., 0.]
        if delta:
            with open(os.path.join(delta, "delta.json"), encoding="utf-8") as f:
                empieza = json.load(f)["w"]
        x, y = (a["X"], a["y"]) if "X" in a else datos()
        p = Juguete(x, y, a.get("X_val", x), a.get("y_val", y), recipe, empieza,
                    float(a["tarda"]) if "tarda" in a else 0)

        def save(folder):
            for name in ("model.safetensors",) if nuevo else ("delta.safetensors",):
                with open(os.path.join(folder, name), "wb") as f:
                    escribe(f, {"w": p.w})
            with open(os.path.join(folder, "config.json" if nuevo else "delta.json"), "w",
                      encoding="utf-8") as f:
                json.dump({"w": p.w.tolist()}, f)
        return p, save
    adaptador.load, adaptador.create, adaptador.fit = load, create, fit


# lo que se añade al ``torch`` falso para que el proceso motor entrene el juguete
CODIGO = """
def set_num_threads(n): pass
def manual_seed(n): pass
def _parche():
    import _juguete
    from orangecontrib.orange_gualbe_fund.core.adapters import tabicl
    from orangecontrib.orange_gualbe_fund.core.safetensors import write
    _juguete.parchea(tabicl.TabICL, write)
_parche()
"""
