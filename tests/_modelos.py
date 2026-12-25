# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Modelos de mentira para probar lo que hay por encima del motor.

El almacén, el catálogo y las comprobaciones son los de verdad; el motor dice que está listo y las
cuentas las hace numpy, al momento. Lo del proceso motor se prueba en ``test_proceso.py``.
"""
import os
import threading
import time

import numpy as np

from _falso import safetensors
from _util import carpeta

from orangecontrib.orange_gualbe_fund import api, runtime
from orangecontrib.orange_gualbe_fund.core.files import FileLock
from orangecontrib.orange_gualbe_fund.core import setup, sources, training
from orangecontrib.orange_gualbe_fund.core.cancel import check
from orangecontrib.orange_gualbe_fund.core.client import Answer


class Motor:
    """``estado`` es lo que contesta ``status``. Instalar y reparar lo dejan listo."""
    problem = None
    parts = ("base", "tabpfn")

    def __init__(self, estado=api.READY):
        self.estado, self.llamadas, self.pausa = {p: estado for p in self.parts}, [], 0

    def status(self, part="base"):
        return self.estado[part]

    def plan(self, part="base"):
        return type("Plan", (), dict(download=200 * 10 ** 6, installed=800 * 10 ** 6))()

    def install(self, part="base", http=None, progress=None, should_stop=None):
        self.llamadas.append(("install", part))
        for i in range(self.pausa):
            check(should_stop)
            progress and progress("Downloading the engine…", i * 10 ** 6, self.pausa * 10 ** 6)
            time.sleep(.01)
        self.estado[part] = api.READY

    def repair(self, part="base", http=None, progress=None, should_stop=None):
        self.llamadas.append(("repair", part))
        self.estado[part] = api.READY
        return ["torch"]

    def remove(self, part=None):
        self.llamadas.append(("remove", part))
        self.estado = {p: api.MISSING for p in self.parts}

    def versions(self):
        return {"torch": "2.9.1", "tabicl": "2.0.0", "pillow": "12.0"}

    def size_on_disk(self):
        return {"cp311": 800 * 10 ** 6}


class Cliente:
    """Contesta como el proceso motor. ``pedidos`` son las peticiones; ``falla``, un error que
    dar; ``tarda``, segundos; ``cerrado``, las veces que se ha cerrado."""

    def __init__(self):
        self.pedidos, self.falla, self.tarda, self.cerrado = [], None, 0, 0
        self.avisos, self.lock = (), threading.Lock()
        self.paso = 0                 # segundos por paso al entrenar
        self.falla_al = None          # al llegar a este paso, el proceso se muere
        self.ocupa = 0                # bytes de la GPU que dice usar al entrenar
        self.otro = None

    def close(self, wait=True):
        self.cerrado += 1

    def another(self, gpu_memory_gb):
        """El proceso aparte en que se entrena. Se guarda en ``otro``."""
        self.otro = Cliente()
        self.otro.paso, self.otro.falla_al = self.paso, self.falla_al
        self.otro.ocupa = self.ocupa
        return self.otro

    def request(self, op, params=None, arrays=None, progress=None, should_stop=None,
                on_event=None, grace=None):
        if op == "fit":
            self.pedidos.append((op, params, arrays))
            with FileLock(os.path.join(params["folder"], "lock")).held(timeout=3):
                with open(os.path.join(params["folder"], "who"), "w", encoding="utf-8") as f:
                    f.write(params.get("who") or "")
                return self._entrena(params, arrays or {}, progress, on_event, should_stop)
        with self.lock:
            self.pedidos.append((op, params, arrays))
            fin = time.monotonic() + self.tarda
            while time.monotonic() < fin:
                check(should_stop)
                progress and progress("Computing…", 1, 2)
                time.sleep(.005)
            check(should_stop)
            if self.falla is not None:
                raise self.falla
            data, out = self._contesta(op, params, arrays)
        return Answer(data, out, "cpu", .01, tuple(self.avisos))

    def _entrena(self, params, a, progress, on_event, should_stop):
        """El entrenamiento de juguete, con el bucle y los puntos de verdad."""
        from _juguete import Juguete, datos
        cliente = self

        class Ctx:
            avisos, gpu = [], 0

            def memory(self, before=0):
                self.gpu = max(self.gpu, before, cliente.ocupa)
                return self.gpu

            @property
            def stopping(self):
                return bool(should_stop and should_stop())

            def progress(self, etapa, hecho, total):
                if cliente.falla_al is not None and hecho >= cliente.falla_al:
                    raise api.WorkerDied("The engine closed unexpectedly ({}). Try again: it starts "
                                         "by itself.", "SIGKILL")
                progress and progress(etapa, hecho, total)

            def event(self, d):
                on_event and on_event(d)

            def warn(self, clave, *fmt):
                self.avisos = self.avisos + [api.LocalizedMessage(clave, *fmt)]
        ctx, nuevo, r = Ctx(), params["model"] is None, params["recipe"]
        x, y = datos()
        if "X" in a and a["X"].shape[1]:
            x, y = np.nan_to_num(a["X"][:, :3]), np.asarray(a["y"], dtype=float)
            x, y = (x - x.mean(0)) / (x.std(0) + 1e-9), (y - y.mean()) / (y.std() + 1e-9)
        p = Juguete(x, y, x, y, dict(r, rate=min(r["rate"] * 10, .02)),
                    None if nuevo else np.zeros(x.shape[1]), self.paso)
        got = training.run(p, r, training.Points(params["folder"]), ctx,
                           params.get("finish", False))
        out = os.path.join(params["folder"], "out")
        os.makedirs(out, exist_ok=True)
        for n in ("model.safetensors", "config.json") if nuevo else (
                "delta.safetensors", "delta.json"):
            with open(os.path.join(out, n), "wb") as f:
                f.write(safetensors(w=p.w) if n.endswith("s") else b"{}")
        return Answer({"history": got.history, "best": got.best, "step": got.step, "why": got.why,
                       "seconds": got.seconds, "gpu_bytes": ctx.memory(), "learning": len(p.w),
                       "libraries": {"torch": "2.9.1"}, "files": sorted(os.listdir(out))}, {},
                      "cpu", .01, tuple(ctx.avisos))

    def _contesta(self, op, params, a):
        if op == "status":
            return {"models": [], "ram_bytes": 10 ** 9, "gpu_bytes": 0}, {}
        if op == "thumbnails":
            return self._reducidas(params["paths"], params["size"])
        if "paths" in params:
            return self._imagenes(params["paths"])
        if "series" in params:
            return self._series(params, a)
        x, y, new = np.nan_to_num(a["X_train"]), a["y_train"], np.nan_to_num(a["X_test"])
        s = x.std(axis=0) + 1e-9
        d = np.stack([(((x - r) / s) ** 2).sum(axis=1) for r in new])
        delta = (params.get("model") or {}).get("delta") or ()
        vecinos = 15 if "delta.json" in delta else 5          # el que se ha ajustado cambia
        cerca = np.argsort(d, axis=1, kind="stable")[:, :vecinos]
        if params["task"] == api.REGRESSION:
            return {}, {"prediction": y[cerca].mean(axis=1)}
        p = np.stack([(y[cerca] == k).mean(axis=1) for k in range(params["classes"])], axis=1)
        return {}, {"proba": p}

    @staticmethod
    def _reducidas(rutas, lado):
        from orangecontrib.orange_gualbe_fund.core.adapters.image import thumbnails
        nada = type("Ctx", (), {"progress": staticmethod(lambda *a: None)})
        fallos, pixeles = thumbnails(rutas, lado, nada)
        return {"failures": fallos}, {"pixels": pixeles}

    @staticmethod
    def _imagenes(rutas):
        from PIL import Image
        filas, fallos = np.full((len(rutas), 6), np.nan, dtype=np.float32), []
        for i, r in enumerate(rutas):
            try:
                with Image.open(r) as im:
                    m = np.asarray(im.convert("RGB").resize((8, 8)), dtype=float)
                filas[i] = np.hstack([m.mean(axis=(0, 1)), m.std(axis=(0, 1))])
            except FileNotFoundError:
                fallos.append([i, "The file does not exist.", []])
            except Exception:  # pylint: disable=broad-except
                fallos.append([i, "It is not an image, or its format is not supported.", []])
        return {"failures": fallos}, {} if len(fallos) == len(rutas) else {"embedding": filas}

    @staticmethod
    def _series(params, a):
        """El último valor, y un abanico que se abre."""
        h, q = params["horizon"], np.array(params["quantiles"])
        filas, puntos = [], []
        for i in range(params["series"]):
            for y in a["target/%d" % i]:
                y = y[np.isfinite(y)]
                paso = np.abs(np.diff(y)).mean() if len(y) > 1 else 0
                ancho = paso * np.sqrt(np.arange(1, h + 1))
                puntos.append(np.full(h, y[-1]))
                filas.append(y[-1] + ancho[:, None] * (q - .5)[None] * 2)
        return {"quantiles": list(q)}, {"quantiles": np.array(filas),
                                        "prediction": np.array(puntos)}


class Modelos(api.Models):
    """``descargados``: claves del catálogo que ya están. La red es ``http`` (nada, si no)."""

    def __init__(self, *descargados, motor=api.READY, http=None):
        super().__init__(carpeta(), http=http or object(), client=Cliente())
        self.engine = Motor(motor)
        self.bajadas, self.pausa = [], 0
        for k in descargados:
            self.guarda(self.ficha(k))

    def ficha(self, key):
        return next(e for e in self.catalog if e.key == key)

    def guarda(self, entry):
        """Una versión con la identidad del catálogo y unos pesos diminutos."""
        path = os.path.join(carpeta(), "m")
        with open(path, "wb") as f:
            f.write(safetensors(layer__0__a=np.zeros((4, 4)), layer__1__a=np.zeros((4, 4)),
                                head__w=np.zeros((2, len(entry.key)))))
        return sources._save(self.store, entry, {"model.safetensors": path}, None)

    def download(self, entry, progress=None, should_stop=None):
        self.store.require_accepted(entry.licence_record())
        self.bajadas.append(entry.key)
        for i in range(self.pausa):
            check(should_stop)
            progress and progress(i * 10 ** 6, self.pausa * 10 ** 6)
            time.sleep(.01)
        return self.guarda(entry)

    def sign_in(self, entry, progress=None, should_stop=None):
        self.bajadas.append("login " + entry.key)
        return self.guarda(entry)


def usa(*descargados, **kw):
    """Pone unos modelos falsos en lugar de los del usuario y los devuelve."""
    from orangecontrib.orange_gualbe_fund import images
    images.cache.clear()
    m = Modelos(*descargados, **kw)
    runtime.use(m)
    return m


def informe(auc=.9, datos="a" * 64, cortes="b" * 64, **mas):
    """Una evaluación completa, como las que guarda Foundation Evaluation."""
    return dict({
        "format": 1, "task": "classification", "main": "auc", "metrics": {"auc": auc, "f1": .8},
        "reference": {"name": "CatBoost", "metrics": {"auc": .85, "f1": .79}},
        "beats_reference": auc > .85, "difference": {"value": auc - .85, "low": auc - .86, "high": auc - .84,
                       "p": .01, "n": 5, "why": "", "compared": 1},
        "partitions": {"fingerprint": cortes, "cuts": 5}, "seed": 0,
        "data": {"fingerprint": datos, "rows": 100}, "libraries": {"torch": "2.9"},
        "device": "cpu", "cost": {"seconds": 3.}}, **mas)


def propia(m, nombre, peso, base, padre=None, evaluada=None, **mas):
    """Una versión propia, como las que hará el entrenamiento: unos pesos diminutos sobre una
    base."""
    path = os.path.join(carpeta(), "m")
    with open(path, "wb") as f:
        f.write(safetensors(a=[float(peso)] * 5000))
    e = m.store.get(base)
    v = m.store.add(api.new_manifest(
        nombre, e["adapter"], e["tasks"], dict(e["licence"]), base=base, parent=padre, **mas),
        {"model.safetensors": path})
    if evaluada is not None:
        v = m.store.add_metrics(v["id"], informe(evaluada))
    return v


def base_libre(m, **mas):
    """Un modelo descargado que no está en el catálogo: se puede exportar e importar aunque sus pesos
    sean de mentira."""
    path = os.path.join(carpeta(), "m")
    with open(path, "wb") as f:
        f.write(safetensors(b=[1.] * 3000))
    lic = {"id": "mit", "name": "MIT", "url": "", "restricted": False, "text_id": None,
           "subject": "a/b"}
    return m.store.add(dict(api.new_manifest(
        "Base libre", "tabicl", ["classification", "regression"], lic, kind=api.BASE,
        state=api.ACTIVE), **mas), {"model.safetensors": path})


def familia(m, base=None):
    """Tres versiones de un modelo ajustado: validada, activa y borrador."""
    base = base or m.ficha("tabiclv2").version_id
    receta = lambda lr: {"mode": "lora", "epochs": 20, "optimizer": {"lr": lr}}
    datos = {"fingerprint": "c" * 64, "rows": 1200}
    a = propia(m, "Riesgo cardíaco", 1, base, evaluada=.84, recipe=receta(.01), seed=1, data=datos,
               libraries={"torch": "2.9.1"})
    b = propia(m, "Riesgo cardíaco", 2, base, a["id"], .91, recipe=receta(.001), seed=1, data=datos,
               libraries={"torch": "2.9.1"})
    for v in (a, b):
        m.store.set_state(v["id"], api.ACTIVE)
    c = propia(m, "Riesgo cardíaco", 3, base, b["id"], recipe=receta(.0005), seed=2, data=datos,
               libraries={"torch": "2.9.1"})
    return a["id"], b["id"], c["id"]


def ref(m, key):
    return api.ModelRef.of_entry(m.ficha(key))


def espacio(bytes_):
    """Simula el espacio libre del disco. Devuelve la función que lo deja como estaba."""
    antes, setup.free_space = setup.free_space, lambda _: bytes_

    def deshaz():
        setup.free_space = antes
    return deshaz


def fotos(clases=("gatos ñ", "perros"), n=6):
    """Carpeta con una subcarpeta por clase y fotos lisas de colores distintos por clase."""
    from PIL import Image
    base, azar = os.path.join(carpeta(), "mis fotos"), np.random.default_rng(0)
    for k, c in enumerate(clases):
        os.makedirs(os.path.join(base, c))
        for i in range(n):
            color = [30 + 150 * (k == j) + int(azar.integers(40)) for j in range(3)]
            Image.new("RGB", (24, 16), tuple(color)).save(
                os.path.join(base, c, "foto %d á.png" % i))
    return base
