# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""El motor de entrenar: bucle, puntos guardados, diseños, recetas y proceso, con un modelo de
juguete. Con los de verdad se prueba en ``assets/verificar_motor.py``.

``test_entrenar.py [parte…]`` lanza solo esas partes.
"""
from _util import carpeta, check, fin, lanza

import errno
import json
import os
import shutil
import signal
import sys
import threading
import time

import numpy as np

import _juguete
from _falso import safetensors, sitio
from _juguete import Juguete, datos
from orangecontrib.orange_gualbe_fund import api
from orangecontrib.orange_gualbe_fund.core import (design as D, files as fs, recipe as recetas,
                                                   trainer, training)
from orangecontrib.orange_gualbe_fund.core.cancel import Cancelled

RECETA = {"mode": "lora", "seed": 3, "rank": 8, "steps": 60, "every": 5, "patience": 0,
          "rate": .02, "decay": 0.}
LIBRE = {"id": "mit", "name": "MIT", "url": "", "restricted": False, "text_id": None,
         "subject": "a/b"}


class Ctx:
    """Lo que el proceso da al bucle. ``para``: en qué paso piden parar."""

    def __init__(self, para=None, ocupa=0):
        self.para, self.vistos, self.avisos, self.paso = para, [], [], 0
        self.gpu = ocupa

    def memory(self, before=0):
        self.gpu = max(self.gpu, before)
        return self.gpu

    @property
    def stopping(self):
        return self.para is not None and self.paso >= self.para

    def progress(self, _, hecho, total):
        self.paso = hecho

    def event(self, d):
        self.vistos.append(json.loads(json.dumps(d)))

    def warn(self, clave, *fmt):
        self.avisos.append(clave.format(*fmt))


def juguete(receta=None, **kw):
    x, y = datos()
    return Juguete(x[:40], y[:40], x[40:], y[40:], receta or RECETA, **kw)


def entrena(d, para=None, receta=None, finish=False, **kw):
    p, c = juguete(receta, **kw), Ctx(para)
    return p, c, training.run(p, receta or RECETA, training.Points(d), c, finish)


def bucle():
    entero, c, r = entrena(carpeta())
    check(r.step == 60 and r.why == training.STEPS and [h["step"] for h in r.history] ==
          list(range(0, 61, 5)) and r.history[0]["loss"] is None, "mide antes de empezar y cada poco")
    valores = [h["value"] for h in r.history]
    check(r.best == r.history[int(np.argmin(valores))]["step"] and entero.measure() == min(valores)
          and min(valores) < .1 * valores[0], "se queda con el mejor momento, no con el último")
    check(c.vistos[-1]["steps"] == 60 and c.vistos[-1]["left"] is not None
          and len(c.vistos[-1]["history"]) == 13, "cuenta cómo va y lo que queda")

    d = carpeta()
    for hasta in (7, 23, 24, 41):
        lanza(Cancelled, lambda h=hasta: entrena(d, h), "pausa en %d" % hasta)
    p, _, r2 = entrena(d)
    check(np.array_equal(p.w, entero.w) and [h["value"] for h in r2.history] == valores
          and [h["loss"] for h in r2.history] == [h["loss"] for h in r.history] and r2.best == r.best
          and p.pasos[0] == 41, "cuatro pausas: los mismos números, sin repetir pasos")
    check(r2.seconds > 0, "el tiempo de antes cuenta")

    ruido = dict(RECETA, patience=3, steps=400, rate=.05)
    p, _, r = entrena(carpeta(), receta=ruido)
    check(r.why == training.PATIENCE and r.step == r.best + 15 and r.step < 400,
          "para si deja de mejorar")
    d = carpeta()
    lanza(Cancelled, lambda: entrena(d, r.step - 3, ruido), "pausa a punto de parar")
    q, _, r2 = entrena(d, receta=ruido)
    check(r2.step == r.step and np.array_equal(p.w, q.w), "la paciencia también sigue donde iba")

    d = carpeta()
    lanza(Cancelled, lambda: entrena(d, 20), "terminar ya: se pausa")
    p, _, r = entrena(d, finish=True)
    check(r.why == training.ASKED and r.step == 20 and not p.pasos and p.measure() == min(
        h["value"] for h in r.history), "y se queda con lo mejor, sin dar más pasos")

    d = carpeta()
    lanza(Cancelled, lambda: training.run(juguete(), RECETA, training.Points(d), Ctx(20, 900)), "pausa")
    c = Ctx(40, 100)
    lanza(Cancelled, lambda: training.run(juguete(), RECETA, training.Points(d), c), "otra")
    check(c.gpu == 900 and training.Points(d).peek()["gpu_bytes"] == 900,
          "la memoria que se guarda es la del momento en que más usó, también antes de una pausa")
    ficha = os.path.join(d, "point-40.json")
    vieja = fs.read_json(ficha)
    del vieja["gpu_bytes"]
    fs.write_json(ficha, vieja)
    c = Ctx(ocupa=5)
    check(training.run(juguete(), RECETA, training.Points(d), c).step == 60 and c.gpu == 5,
          "y un punto de antes, sin ese dato, vale igual")

    p, c, r = entrena(carpeta(), rompe=33)
    check(r.why == training.UNSTABLE and r.step == 34 and np.isfinite(p.w).all() and any(
        "step 34" in a for a in c.avisos), "si se descontrola, vuelve al mejor de antes y lo dice")
    lanza(api.ModelError, lambda: entrena(carpeta(), rompe=2), "sin nada bueno, falla", "rate")
    x, y = datos()
    malo = Juguete(x, y, x, y * np.nan, RECETA, [0., 0, 0])
    lanza(api.ModelError, lambda: training.run(malo, RECETA, training.Points(carpeta()), Ctx()),
          "validación que no se puede medir", "validation")
    poco = dict(RECETA, rate=1e-7)
    p = Juguete(x, y, x, y, poco, [1., -2., .5])
    r = training.run(p, poco, training.Points(carpeta()), Ctx())
    check(r.best == 0, "una mejora ridícula no cuenta como mejora")


def puntos():
    bueno = entrena(carpeta())[0].w
    d = carpeta()
    lanza(Cancelled, lambda: entrena(d, 12), "uno")
    lanza(Cancelled, lambda: entrena(d, 31), "dos")
    P = training.Points(d)
    check(P.names() == ["point-31", "point-12"] and P.peek()["step"] == 31, "guarda los dos últimos")
    copia = lambda: shutil.copytree(d, os.path.join(carpeta(), "c"))

    def sigue(estropea, texto, desde):
        c = copia()
        estropea(c)
        p, _, _ = entrena(c)
        check(np.array_equal(p.w, bueno) and p.pasos[0] == desde, texto)
    corta = lambda n: lambda c: os.truncate(os.path.join(c, n), 30)
    quita = lambda n: lambda c: os.remove(os.path.join(c, n))

    def cambia(c):
        with open(os.path.join(c, "point-31.safetensors"), "r+b") as f:
            f.seek(-4, 2)
            f.write(b"\1\2\3\4")
    sigue(lambda c: None, "entero: sigue en el último", 31)
    sigue(corta("point-31.safetensors"), "cortado a mitad: vale el anterior", 12)
    sigue(cambia, "mismo tamaño y otros bytes: vale el anterior", 12)
    sigue(quita("point-31.json"), "sin su ficha no es un punto", 12)
    sigue(corta("point-31.json"), "ficha cortada", 12)
    sigue(lambda c: open(os.path.join(c, ".tmp-point-40"), "wb").close(),
          "a medio escribir: no molesta", 31)
    sigue(lambda c: [os.remove(os.path.join(c, n)) for n in os.listdir(c)], "nada: desde cero", 0)

    # disco lleno: el entrenamiento sigue, y al parar lo dice
    antes = training.Points.write
    c = copia()

    def lleno(self, name, arrays, state):
        with open(os.path.join(self.folder, ".tmp-" + name), "wb") as f:
            f.write(b"x")
        raise OSError(errno.ENOSPC, "No space left on device")
    training.Points.write = lleno
    cada, training.SAVE_EVERY = training.SAVE_EVERY, 0
    try:
        p, ctx, _ = entrena(c)
        check(np.array_equal(p.w, bueno) and any("No space" in a for a in ctx.avisos),
              "disco lleno: avisa y sigue")
        lanza(api.ModelError, lambda: entrena(c, 45), "al parar dice desde dónde seguirá", "step 31")
    finally:
        training.Points.write, training.SAVE_EVERY = antes, cada
    p, _, _ = entrena(c)
    check(np.array_equal(p.w, bueno) and p.pasos[0] == 31, "y el punto anterior sigue bien")

    # cada pocos segundos, sin que lo pidan
    d, training.SAVE_EVERY = carpeta(), 0
    try:
        entrena(d, tarda=.001)
        check(len(training.Points(d).names()) == 2, "guarda sin que se lo pidan y limpia")
    finally:
        training.SAVE_EVERY = cada

    raiz = carpeta()
    T = training.Trainings(raiz)
    k = training.key_of("a", {"b": 1})
    check(k == training.key_of("a", {"b": 1}) != training.key_of("a", {"b": 2}) and len(k) == 32,
          "la clave sale de lo que decide el resultado")
    f = T.begin(k, {"name": "uno", "recipe": {"steps": 60}, "base": "v1", "parent": None})
    lanza(Cancelled, lambda: entrena(f, 31), "a medias")
    j = T.get(k)
    check((j.step, j.steps, j.running) == (31, 60, False) and j.bytes > 100 and [
        x.key for x in T.all()] == [k] and T.needs("v1") and not T.needs("v2"), "se ve en la lista")
    lock = fs.FileLock(os.path.join(f, "lock"))
    with lock.held():
        check(T.get(k).running, "se nota si está en marcha")
        lanza(api.ModelError, lambda: T.remove(k), "y entonces no se borra", "running")
    check(T.remove(k) > 100 and T.all() == [] and T.get(k) is None, "borrar")
    lanza(ValueError, lambda: T.folder("../../algo"), "nombres raros")
    os.makedirs(os.path.join(raiz, "trainings", "f" * 32))
    check(T.all() == [], "una carpeta que no es un entrenamiento")


def disenos():
    for k, tipo in D.KINDS.items():
        n = [D.Design.new(k, s) for s in D.SIZES]
        check([d.size for d in n] == list(D.SIZES) and not any(d.problems() for d in n)
              and n[0].parameters < n[1].parameters < n[2].parameters <= D.MAX_PARAMETERS
              and all(sum(b.parameters for b in d.blocks()) == d.parameters for d in n),
              "%s: %s" % (k, [d.parameters for d in n]))
        vistos = {f.key for b in n[0].blocks() for f in b.fields}
        check(vistos == {f.key for f in tipo.fields}, "todo lo que se puede cambiar está en el dibujo")
        for d in n:
            check(D.Design.from_dict(json.loads(json.dumps(d.to_dict()))) == d, "ida y vuelta")
            json.dumps(d.config())
    d = D.Design.new("transformer").change(width=48, heads=8)
    check("" == d.size and not d.problems(), "a mano")
    dice = lambda d, texto: check(len(d.problems()) == 1 and texto in str(d.problems()[0]),
                                  "%s: %s" % (d.values, [str(x) for x in d.problems()]))
    dice(D.Design.new("transformer").change(heads=6, width=64), "attention heads (6)")
    dice(D.Design.new("series").change(heads=3, width=64), "multiple of the attention")
    dice(D.Design.new("table").change(heads=6, width=48).change(heads=8, width=192, context=12)
         .change(width=256, columns=4, rows=4), "million")
    dice(D.Design.new("transformer").change(patch=12), "side of a piece (12)")
    grande = D.Design.new("transformer").change(width=384, layers=12, heads=8)
    check(grande.parameters < D.MAX_PARAMETERS and not grande.problems(), "el mayor de imágenes cabe")

    bien = D.Design.new("series", "small", name="Mío").to_dict()
    cambia = lambda **kw: dict(bien, **kw)
    for texto, x in (
            ("tamaño absurdo", cambia(values=dict(bien["values"], width=10 ** 9))),
            ("negativo", cambia(values=dict(bien["values"], layers=-1))),
            ("texto donde va un número", cambia(values=dict(bien["values"], layers="3"))),
            ("verdadero no es 1", cambia(values=dict(bien["values"], layers=True))),
            ("falta un valor", cambia(values={})), ("tipo inventado", cambia(kind="os.system")),
            ("modo inventado", cambia(mode="exec")), ("sin nombre", cambia(name="")),
            ("nombre enorme", cambia(name="x" * 10 ** 5)), ("no es un diseño", []),
            ("nada", None), ("ajuste sin modelo", cambia(mode="lora")),
            ("tarea que no hace", dict(D.Design.new("table").to_dict(), task="forecast"))):
        lanza(api.ModelError, lambda x=x: D.Design.from_dict(x), texto, "damaged")
    lanza(api.ModelError, lambda: D.Design.from_dict(cambia(format=99)), "del futuro", "newer")
    m = api.Models(carpeta())
    r = api.default(m, api.TABLE)
    a = D.Design.tune(r, "last")
    check(D.Design.from_dict(json.loads(json.dumps(a.to_dict()))) == a and a.data == "table"
          and a.tasks == r.tasks and a.name == "TabICLv2 (adjusted)" and not a.problems(), "un ajuste")
    lanza(api.ModelError, lambda: D.Design.from_dict(dict(a.to_dict(), rank=10 ** 6)),
          "rango absurdo", "damaged")


def recetario():
    m = api.Models(carpeta())
    r = api.default(m, api.TABLE)
    for d in [D.Design.new(k, s) for k in D.KINDS for s in D.SIZES] + [
            D.Design.tune(r, x) for x in ("lora", "last")]:
        for forma in (recetas.Shape(20, 1, 40, 1), recetas.Shape(10 ** 6, 500, 10 ** 6, 512)):
            x = recetas.check(recetas.default(d, forma))
            check(recetas.memory(d, x, 10 ** 6) > 0 and all(k in x for k in recetas.shown(d)),
                  "%s %s: %d pasos" % (d.kind or "ajuste", d.size or d.mode, x["steps"]))
    x = recetas.default(D.Design.tune(r), recetas.Shape(100, 5))
    for k, v in (("steps", 0), ("steps", 10 ** 12), ("rate", 5), ("rate", float("nan")),
                 ("rows", 1.5), ("every", True), ("rate", "1")):
        lanza(api.ModelError, lambda k=k, v=v: recetas.check(dict(x, **{k: v})), "%s=%r" % (k, v))
    # lo que ocuparon y tardaron de verdad unos transformer de imágenes (M4 Max, 40 pasos o menos):
    # (lado, trozo, anchura, cabezas, capas, lote), GB, pasos, segundos
    for v, real, pasos, tardo in (
            ((32, 16, 384, 2, 1, 2), .078, 20, .6), ((64, 16, 384, 8, 12, 8), .422, 20, .7),
            ((32, 8, 384, 3, 3, 48), .221, 10, .4), ((64, 4, 192, 4, 2, 8), .162, 10, .4),
            ((160, 8, 128, 4, 1, 8), 1.161, 10, .4), ((48, 4, 96, 8, 8, 16), 1.244, 20, .5),
            ((64, 8, 96, 4, 4, 8), .036, 100, .8), ((64, 8, 96, 4, 4, 20), .062, 100, .8),
            ((64, 8, 96, 4, 4, 32), .104, 100, .9), ((64, 8, 192, 4, 6, 8), .104, 100, .9),
            ((64, 8, 192, 4, 6, 20), .204, 100, 1.), ((64, 8, 192, 4, 6, 32), .263, 100, 1.2),
            ((96, 8, 256, 8, 8, 8), .322, 60, 1.), ((96, 8, 256, 8, 8, 20), 1.228, 60, 1.6),
            ((96, 8, 256, 8, 8, 32), 1.261, 60, 2.3), ((96, 4, 192, 6, 4, 8), 1.152, 40, 1.),
            ((96, 4, 192, 6, 4, 20), 2.259, 40, 5.5), ((96, 4, 192, 6, 4, 32), 2.230, 40, 6.5),
            ((160, 8, 256, 8, 8, 8), 1.228, 40, 1.6), ((160, 8, 256, 8, 8, 20), 2.369, 40, 6.4),
            ((160, 8, 256, 8, 8, 32), 3.375, 40, 9.2), ((160, 4, 192, 6, 4, 8), 3.383, 20, 4.4),
            ((160, 4, 192, 6, 4, 20), 6.001, 20, 8.4), ((160, 4, 192, 6, 4, 32), 10.363, 20, 13.7),
            ((160, 16, 384, 8, 12, 32), 2.360, 40, 4.2), ((128, 4, 48, 8, 1, 20), 2.535, 40, 5.),
            ((160, 4, 384, 2, 4, 20), 6.661, 20, 9.6), ((128, 4, 256, 8, 6, 20), 5.871, 20, 7.3),
            ((160, 4, 384, 8, 12, 8), 6.991, 10, 8.2), ((160, 4, 384, 8, 12, 20), 17.026, 10, 19.1),
            ((160, 4, 384, 8, 12, 32), 26.586, 10, 29.8)):
        foto = D.Design.new("transformer").change(
            **dict(zip(("size", "patch", "width", "heads", "layers"), v)))
        x = dict(recetas.default(foto, recetas.Shape(200)), batch=v[-1], steps=pasos, every=pasos // 2)
        dice = recetas.memory(foto, x, foto.parameters) / 1e9
        check(real < dice < (2 if foto.size else 3) * real,
              "%s: ocupa %.2f GB y se calculan %.2f" % (v, real, dice))
        dice = recetas.seconds(foto, x, foto.parameters, pasos)
        check(tardo / 1.6 < dice < 1.6 * tardo, "%s: tarda %.1f s y se calculan %.1f" % (v, tardo, dice))
    d = D.Design.new("transformer", "medium")
    x = dict(recetas.default(d, recetas.Shape(5000)), batch=512)
    check("GB" in str(recetas.fits(d, x, d.parameters, 8 * 10 ** 9)) and recetas.fits(
        d, dict(x, batch=8), d.parameters, 64 * 10 ** 9) is None
        and recetas.fits(d, x, d.parameters, None) is None, "avisa antes de empezar si no cabe")


# -- el proceso ------------------------------------------------------------------------------------

def motor():
    """``(modelos, rutas)`` con el proceso de verdad, las bibliotecas falsas y el juguete."""
    rutas = sitio(carpeta())
    with open(os.path.join(rutas, "torch", "__init__.py"), "a", encoding="utf-8") as f:
        f.write(_juguete.CODIGO)
    shutil.copy(_juguete.__file__, rutas)
    m = api.Models(carpeta())
    m.client = api.Client(m.engine, paths=[rutas])
    return m


def base(m, licencia=None, nombre="Base", valor=1., **mas):
    path = os.path.join(carpeta(), "m")
    with open(path, "wb") as f:
        f.write(safetensors(b=[valor] * 30))
    v = m.store.add(dict(api.new_manifest(
        nombre, "tabicl", ["classification", "regression"], licencia or LIBRE, kind=api.BASE,
        state=api.ACTIVE), **mas), {"model.safetensors": path})
    return api.ModelRef.of_manifest(v, m.catalog)


def encargo(ref=None, tarda=0., diseno=None, **receta):
    x, y = datos()
    a = {"X": x[:40], "y": y[:40], "X_val": x[40:], "y_val": y[40:], "tarda": np.array(tarda)}
    d = diseno or (D.Design.tune(ref) if ref is not None else D.Design.new("table", task="regression"))
    r = dict(RECETA, mode=d.mode, rows=40, batch=2, **receta)
    return trainer.Order(d, "regression", r, {"classes": None}, a, ["a" * 64],
                         {"fingerprint": "a" * 64, "rows": 40})


def pesos(m, v):
    with open(m.store.spec(v)["delta"]["delta.json"]["path"], encoding="utf-8") as f:
        return json.load(f)["w"]


def pausa(m, o, paso):
    """Entrena y pide parar al llegar a un paso."""
    visto = []

    def mira(d):
        if d["step"] >= paso:
            visto.append(d["step"])
    trainer.train(m, o, on_event=mira, should_stop=lambda: bool(visto))


def proceso():
    m = motor()
    r = base(m)
    eventos, pasos = [], []
    t = trainer.train(m, encargo(r), lambda *a: pasos.append(a), eventos.append)
    v = t.manifest
    check(v["base"] == r.version and v["parent"] is None and v["state"] == api.DRAFT
          and v["recipe"]["steps"] == 60 and v["recipe"]["design"]["mode"] == "lora"
          and v["seed"] == 3 and v["data"]["rows"] == 40 and v["training"]["device"] == "cpu"
          and v["libraries"].get("torch") and v["tasks"] == ["regression"],
          "receta, semilla, base, datos, bibliotecas y dispositivo en el manifiesto")
    check(len(v["training"]["history"]) == 13 and v["training"]["best"] == t.best > 0
          and eventos and any(p[0] == "Training…" for p in pasos), "la curva, y se ve en vivo")
    check(training.Trainings(m.store.root).all() == [] and m.client.pid is None,
          "no queda nada a medias, y ha ido en otro proceso que el de predecir")
    bueno = pesos(m, v["id"])
    veces = trainer.train(m, encargo(r))
    check(veces.again and veces.manifest["id"] == v["id"] and len(m.store.versions(kind="own")) == 1,
          "lo mismo otra vez: la versión que ya había")
    otra = encargo(r)
    otra.prints = ["b" * 64]
    check(otra.key != encargo(r).key != encargo(r, seed=4).key, "otros datos o semilla: otra clave")

    # interrumpir de todas las maneras
    m.store.delete(v["id"])
    lanza(Cancelled, lambda: pausa(m, encargo(r, .01), 15), "pausa")
    (j,) = training.Trainings(m.store.root).all()
    check(15 <= j.step < 60 and not j.running and j.info["name"] == "Base (adjusted)"
          and D.Design.from_dict(j.info["design"]).base == r, "se guarda con su diseño")
    lanza(api.StoreError, lambda: m.store.delete(r.version), "su base no se puede borrar", "training")
    pid = []

    def mata(d):
        if d["step"] >= j.step + 10 and not pid:
            for c in list(api.Client.__init__.__globals__["_alive"]):
                if c.gentle and c.pid:
                    pid.append(c.pid)
                    os.kill(c.pid, signal.SIGKILL)
    lanza(api.WorkerDied, lambda: trainer.train(m, encargo(r, .01), on_event=mata), "lo matan")
    t = trainer.train(m, encargo(r))
    check(pesos(m, t.manifest["id"]) == bueno and pid, "sigue y sale idéntico")
    lanza(Cancelled, lambda: pausa(m, encargo(r, .01, seed=9), 15), "otra pausa")
    t = trainer.train(m, encargo(r, seed=9), finish=True)
    check(t.why == training.ASKED and t.step < 60 and t.manifest is not None, "terminar ya")

    # dos a la vez
    uno, dos = [], []
    hilo = threading.Thread(target=lambda: uno.append(
        trainer.train(m, encargo(r, .07, seed=20), on_event=dos.append)))
    hilo.start()
    while not dos:
        time.sleep(.01)
    lanza(api.ModelError, lambda: trainer.train(m, encargo(r, seed=20)), "el mismo en dos sitios",
          "another window")
    o = encargo(r, seed=20)
    lanza(api.WorkerError, lambda: m.client.request("fit", dict(
        o.params, folder=training.Trainings(m.store.root).folder(o.key), adapter="tabicl",
        options={}, recipe=o.recipe, model=None), o.arrays), "también desde la otra app",
        "another window")
    lanza(api.ModelError, lambda: training.Trainings(m.store.root).remove(encargo(r, seed=20).key),
          "en marcha no se borra", "running")
    t = trainer.train(m, encargo(r, seed=21))
    check(t.manifest is not None and hilo.is_alive(), "otro distinto, a la vez")
    hilo.join()
    check(uno and uno[0].manifest["id"] != t.manifest["id"], "y acaban los dos")

    # seguir desde una versión propia, y desde cero
    hija = trainer.train(m, encargo(api.ModelRef.of_manifest(t.manifest, m.catalog), rate=.03))
    check(hija.manifest["parent"] == t.manifest["id"] and hija.manifest["base"] == r.version,
          "un ajuste de un ajuste: padre y base")
    p = trainer.train(m, encargo())
    v = p.manifest
    check(v["base"] is None and v["licence"]["id"] == "own" and set(v["files"]) == {
        "model.safetensors", "config.json"} and v["recipe"]["design"]["values"], "desde cero")

    # licencias y prohibiciones
    cc = dict(LIBRE, id="cc-by-nc-4.0", name="CC BY-NC 4.0", restricted=True)
    caro = base(m, cc, "Restringido", 2., forbids=["commercial", "distribution"])
    try:
        t = trainer.train(m, encargo(caro))
    except api.LicenceError:
        m.store.accept(cc)
        t = trainer.train(m, encargo(caro))
    check(t.manifest["licence"]["restricted"] and set(t.manifest["forbids"]) == {
        "commercial", "distribution"}, "hereda la licencia y lo que prohíbe")
    v = m.store.add(api.new_manifest("TabPFN", "tabpfn", ["classification"], LIBRE, kind=api.BASE,
                                     state=api.ACTIVE), {"model.safetensors": _pesos(5.)})
    lanza(api.ModelError, lambda: trainer.train(m, encargo(api.ModelRef.of_manifest(v, m.catalog))),
          "TabPFN no se ajusta", "licence")
    v = m.store.add(api.new_manifest("Chronos-3", "chronos", ["forecast"], LIBRE, kind=api.BASE,
                                     state=api.ACTIVE), {"model.safetensors": _pesos(6.)})
    lanza(api.ModelError, lambda: trainer.train(m, encargo(api.ModelRef.of_manifest(v, m.catalog))),
          "Chronos-3 tampoco", "not published")

    # si no mejora, no hay versión nueva
    antes = len(m.store.versions(kind="own"))
    t = trainer.train(m, encargo(r, rate=1e-7, steps=10))
    check(t.manifest is None and t.best == 0 and len(t.history) == 3
          and len(m.store.versions(kind="own")) == antes
          and not training.Trainings(m.store.root).all(), "sin mejora: se dice y no se guarda")
    m.client.close()


def _pesos(valor):
    path = os.path.join(carpeta(), "m")
    with open(path, "wb") as f:
        f.write(safetensors(b=[valor] * 30))
    return path


if __name__ == "__main__":
    for prueba in (bucle, puntos, disenos, recetario, proceso):
        if len(sys.argv) == 1 or prueba.__name__ in sys.argv[1:]:
            print("-", prueba.__name__)
            prueba()
    fin()
