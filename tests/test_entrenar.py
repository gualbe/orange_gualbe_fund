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
import types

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


def lista():
    """Mirar los entrenamientos mientras otro hilo empieza y borra uno, como al terminar."""
    t, clave, fallos, fin_ = training.Trainings(carpeta()), "a" * 32, [], time.time() + 1.5
    check(training.Points(t.folder(clave)).peek() is None and not os.path.exists(t.folder(clave)),
          "leer un entrenamiento que ya no está no crea su carpeta")

    def cambia():
        while time.time() < fin_:
            t.begin(clave, {"recipe": {}})
            shutil.rmtree(t.folder(clave), ignore_errors=True)
    otro = threading.Thread(target=cambia)
    otro.start()
    while time.time() < fin_:
        try:
            t.all()
        except OSError as e:
            fallos.append(e)
    otro.join()
    check(not fallos, "borrar uno mientras se mira la lista no da error %s" % fallos[:1])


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


class Gpu:
    """La memoria de la GPU de Apple: guarda un hueco por cada tamaño que ha visto."""

    def __init__(self):
        self.huecos, self.vaciados = set(), 0

    def paso(self, gb):
        self.huecos.add(gb)

    def driver_allocated_memory(self):
        return int((.2 + sum(self.huecos)) * 2 ** 30)

    def current_allocated_memory(self):
        return int(.2 * 2 ** 30)

    def empty_cache(self):
        self.huecos, self.vaciados = set(), self.vaciados + 1


def reserva():
    from orangecontrib.orange_gualbe_fund.core.adapters import tuning

    def pasos(tamanos, disp="mps"):
        p, gpu, vista = tuning.Problem.__new__(tuning.Problem), Gpu(), []
        p.device = disp
        antes, sys.modules["torch"] = sys.modules.get("torch"), types.SimpleNamespace(mps=gpu)
        try:
            for gb in tamanos:
                gpu.paso(gb)
                vista.append(gpu.driver_allocated_memory())
                p._spare()
        finally:
            if antes is None:
                del sys.modules["torch"]
            else:
                sys.modules["torch"] = antes
        return gpu.vaciados, max(vista) / 2 ** 30, p.peak / 2 ** 30
    veces, real, dice = pasos([6] * 200)
    check(veces == 0 and dice == real, "con lotes iguales no se vacía nunca, ocupe lo que ocupe")
    g = np.random.default_rng(0)
    veces, real, dice = pasos(g.choice([2., 2.5, 3., 3.5], 400))
    check(real < 3.7 * 1.1 + 3.5 and dice == real,
          "con lotes distintos se vacía (%d de 400) y no se juntan todos: %.1f GB de 11,2" % (veces, real))
    check(0 < veces < 400, "y no en cada paso")
    veces, real, _ = pasos([3] * 50 + [.5] + [3] * 50)
    check(veces <= 1, "algo distinto entre medias, como medir, no hace vaciar en cada paso")
    veces, real, _ = pasos([.1, .2, .3, .4, .1])
    check(veces == 0, "si ocupa poco, tampoco")
    veces, _, dice = pasos([3, 4, 5], "cpu")
    check(veces == 0 and dice == 0, "en el procesador no se toca")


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
    # lo que ocuparon y tardaron de verdad unos transformer de imágenes (M4 Max, 100 pasos o menos):
    # (lado, trozo, anchura, cabezas, capas, lote), GB, pasos, segundos
    for v, real, pasos, tardo in (
            ((64, 8, 96, 4, 4, 8), 0.036, 100, 0.7), ((64, 8, 96, 4, 4, 20), 0.062, 100, 0.8),
            ((32, 16, 384, 2, 1, 2), 0.078, 20, 0.8), ((64, 8, 96, 4, 4, 32), 0.104, 100, 0.9),
            ((64, 8, 192, 4, 6, 8), 0.104, 100, 0.9), ((64, 4, 192, 4, 2, 8), 0.162, 10, 0.2),
            ((32, 8, 384, 3, 3, 48), 0.187, 10, 0.4), ((64, 8, 192, 4, 6, 20), 0.196, 100, 1.0),
            ((64, 8, 192, 4, 6, 32), 0.255, 100, 1.2), ((96, 8, 256, 8, 8, 8), 0.322, 60, 1.0),
            ((64, 16, 384, 8, 12, 8), 0.422, 20, 0.9), ((96, 4, 192, 6, 4, 8), 1.152, 40, 1.0),
            ((160, 8, 128, 4, 1, 8), 1.161, 10, 0.3), ((96, 8, 256, 8, 8, 20), 1.228, 60, 2.2),
            ((160, 8, 256, 8, 8, 8), 1.228, 40, 2.0), ((48, 4, 96, 8, 8, 16), 1.244, 20, 0.7),
            ((96, 8, 256, 8, 8, 32), 1.270, 60, 2.7), ((96, 4, 192, 6, 4, 32), 2.230, 40, 2.9),
            ((96, 4, 192, 6, 4, 20), 2.259, 40, 2.1), ((64, 4, 384, 4, 8, 20), 2.285, 20, 1.9),
            ((160, 16, 384, 8, 12, 32), 2.327, 40, 3.2), ((160, 8, 256, 8, 8, 20), 2.369, 40, 3.4),
            ((128, 4, 48, 8, 1, 20), 2.528, 40, 1.9), ((160, 4, 96, 3, 3, 20), 2.993, 20, 2.0),
            ((160, 4, 192, 6, 4, 8), 3.333, 20, 2.4), ((160, 8, 256, 8, 8, 32), 3.375, 40, 4.9),
            ((128, 8, 384, 8, 12, 20), 3.400, 20, 2.9), ((128, 4, 256, 8, 6, 20), 5.418, 20, 5.3),
            ((160, 4, 384, 2, 4, 20), 6.573, 20, 7.3), ((160, 4, 384, 8, 12, 8), 6.896, 10, 7.6),
            ((160, 4, 192, 6, 4, 20), 7.196, 20, 5.4), ((160, 4, 192, 6, 4, 32), 10.363, 20, 8.5),
            ((160, 4, 384, 8, 12, 20), 16.942, 10, 15.8),
            ((160, 4, 384, 8, 12, 32), 26.586, 10, 25.7)):
        foto = D.Design.new("transformer").change(
            **dict(zip(("size", "patch", "width", "heads", "layers"), v)))
        x = dict(recetas.default(foto, recetas.Shape(200)), batch=v[-1], steps=pasos, every=pasos // 2)
        dice = recetas.memory(foto, x, foto.parameters) / 1e9
        check(real < dice < (2 if foto.size else 3) * real,
              "%s: ocupa %.2f GB y se calculan %.2f" % (v, real, dice))
        dice = recetas.seconds(foto, x, foto.parameters, pasos)
        check(tardo / 1.6 < dice < max(1.6 * tardo, .6), "%s: tarda %.1f s y se calculan %.1f" % (v, tardo, dice))
    # y lo que ocuparon ajustes de tablas (filas, columnas) y de series (parámetros, lote, contexto)
    ajuste = D.Design.tune(r)
    for filas, columnas, real in (
            (256, 20, 1.72), (346, 13, 2.33), (512, 60, 6.70), (1024, 5, 3.03), (1024, 20, 5.62),
            (1024, 50, 9.99), (1500, 30, 9.98), (2048, 20, 11.08), (2048, 40, 16.33), (4096, 10, 15.70)):
        dice = recetas.memory(ajuste, {"rows": filas, "columns": columnas}, 28_060_107) / 1e9
        check(real < dice < 2 * real, "tabla de %d x %d: ocupa %.2f GB y se calculan %.2f" % (
            filas, columnas, real, dice))
    ajuste = types.SimpleNamespace(data=api.SERIES, mode="lora", kind="")
    for n, lote, atras, real in (
            (27_937_504, 64, 512, 1.35), (27_937_504, 256, 512, 4.50), (27_937_504, 512, 512, 10.97),
            (27_937_504, 64, 2048, 4.47), (27_937_504, 128, 1024, 4.44), (119_482_884, 64, 512, 3.79),
            (119_482_884, 64, 1024, 5.89), (119_482_884, 128, 1024, 11.27)):
        dice = recetas.memory(ajuste, {"batch": lote, "context": atras}, n) / 1e9
        check(real < dice < 2 * real, "ajustar %d series de %d: ocupa %.2f GB y se calculan %.2f" % (
            lote, atras, real, dice))
    # series desde cero: (anchura, cabezas, trozo, capas), lote, contexto, GB
    for v, lote, atras, real in (
            ((128, 4, 16, 3), 256, 512, 1.15), ((192, 4, 16, 4), 256, 1024, 3.36),
            ((256, 8, 16, 6), 128, 512, 1.35), ((256, 8, 16, 6), 256, 512, 3.66),
            ((256, 8, 16, 6), 256, 1024, 6.65), ((256, 8, 4, 6), 128, 512, 3.69),
            ((256, 8, 8, 6), 128, 1024, 3.69), ((384, 8, 16, 8), 128, 1024, 5.65),
            ((384, 8, 32, 8), 256, 1024, 5.66), ((128, 4, 16, 3), 512, 1024, 4.39),
            ((256, 2, 16, 2), 512, 512, 2.26)):
        serie = D.Design.new("series").change(**dict(zip(("width", "heads", "patch", "layers"), v)))
        dice = recetas.memory(serie, {"batch": lote, "context": atras}, serie.parameters) / 1e9
        check(real < dice < 2 * real, "series %s, %d de %d: ocupa %.2f GB y se calculan %.2f" % (
            v, lote, atras, real, dice))
    # medidas con 10 pasos: en las redes pequeñas, y en las que validan más de lo que aprenden, casi
    # todo es la reserva de 1 GB que pide PyTorch en cuanto una matriz pasa de 10 MB
    def cabe(que, real, dice, minimo=.35):
        check(real < dice < max(2.5 * real, minimo), "%s: ocupa %.2f GB y se calculan %.2f" % (que, real, dice))

    for v, lote, atras, real in (
            ((64, 4, 32, 1), 16, 256, 0.018), ((96, 6, 32, 1), 2, 128, 0.018),
            ((64, 2, 4, 1), 2, 1024, 0.043), ((128, 4, 32, 8), 2, 64, 0.051),
            ((64, 2, 16, 6), 2, 512, 0.051), ((64, 2, 4, 2), 16, 128, 0.051),
            ((64, 2, 8, 1), 2, 1024, 0.051), ((64, 2, 4, 1), 2, 2048, 0.051),
            ((64, 2, 16, 1), 2, 4096, 0.051), ((64, 8, 32, 6), 8, 512, 0.06),
            ((96, 4, 32, 2), 16, 1024, 0.068), ((192, 2, 16, 1), 2, 512, 0.068),
            ((192, 2, 16, 1), 2, 256, 0.068), ((192, 2, 8, 1), 2, 128, 0.068),
            ((96, 2, 4, 1), 2, 2048, 0.077), ((256, 2, 16, 1), 2, 256, 0.077),
            ((256, 2, 8, 1), 2, 128, 0.077), ((128, 8, 32, 3), 64, 256, 0.085),
            ((96, 2, 8, 1), 2, 1024, 0.085), ((96, 2, 4, 1), 2, 1024, 0.085),
            ((96, 2, 16, 1), 2, 4096, 0.085), ((128, 2, 8, 1), 2, 1024, 0.085),
            ((128, 2, 4, 1), 2, 1024, 0.085), ((128, 2, 4, 1), 2, 2048, 0.085),
            ((128, 2, 16, 1), 2, 4096, 0.085), ((128, 4, 4, 1), 32, 256, 0.087),
            ((128, 4, 8, 1), 16, 512, 0.093), ((128, 2, 8, 1), 8, 1024, 0.093),
            ((192, 2, 16, 2), 32, 256, 0.093), ((64, 2, 32, 6), 128, 256, 0.094),
            ((384, 8, 32, 1), 2, 256, 0.11), ((256, 2, 16, 1), 2, 512, 0.11),
            ((128, 2, 4, 2), 32, 1024, 0.129), ((384, 3, 16, 1), 2, 256, 0.135),
            ((192, 3, 32, 1), 128, 512, 0.136), ((96, 3, 32, 4), 256, 64, 0.136),
            ((256, 8, 4, 2), 8, 128, 0.136), ((64, 4, 8, 4), 64, 256, 0.137),
            ((192, 3, 8, 3), 64, 128, 0.144), ((64, 2, 4, 2), 64, 1024, 0.154),
            ((384, 3, 8, 1), 2, 128, 0.169), ((192, 2, 16, 2), 64, 512, 0.177),
            ((96, 8, 8, 3), 64, 256, 0.179), ((256, 8, 32, 8), 16, 256, 0.219),
            ((128, 2, 8, 2), 64, 1024, 0.23), ((96, 2, 32, 2), 256, 512, 0.239),
            ((96, 8, 4, 2), 64, 512, 0.255), ((384, 6, 8, 4), 32, 64, 0.262),
            ((128, 8, 8, 2), 64, 512, 0.297), ((192, 2, 8, 4), 128, 128, 0.338),
            ((128, 2, 4, 3), 128, 128, 0.34), ((96, 3, 16, 6), 256, 128, 0.356),
            ((128, 2, 16, 4), 256, 256, 0.457), ((96, 4, 8, 8), 64, 512, 0.649),
            ((192, 2, 8, 1), 2, 512, 1.1), ((192, 2, 16, 1), 2, 1024, 1.108),
            ((192, 2, 16, 2), 64, 1024, 1.119), ((256, 2, 8, 1), 2, 512, 1.125),
            ((256, 2, 16, 1), 2, 1024, 1.125), ((384, 3, 16, 1), 2, 512, 1.142),
            ((384, 3, 16, 1), 2, 1024, 1.142), ((384, 6, 4, 1), 32, 256, 1.143),
            ((384, 6, 4, 1), 64, 256, 1.143), ((128, 4, 32, 2), 256, 256, 1.145),
            ((384, 3, 16, 1), 16, 1024, 1.151), ((384, 8, 8, 1), 128, 1024, 1.151),
            ((384, 3, 8, 1), 2, 512, 1.151), ((384, 3, 16, 2), 2, 512, 1.159),
            ((384, 6, 4, 1), 8, 256, 1.16), ((64, 8, 32, 2), 256, 512, 1.161),
            ((64, 8, 16, 2), 256, 256, 1.161), ((64, 8, 32, 2), 128, 1024, 1.169),
            ((96, 8, 16, 2), 128, 512, 1.169), ((96, 3, 16, 2), 256, 256, 1.17),
            ((96, 6, 32, 2), 256, 512, 1.17), ((96, 6, 8, 8), 256, 128, 1.195),
            ((64, 4, 16, 2), 256, 512, 1.195), ((128, 8, 16, 2), 128, 512, 1.203),
            ((256, 8, 4, 6), 16, 256, 1.21), ((384, 8, 8, 4), 2, 1024, 1.21),
            ((384, 6, 4, 4), 32, 256, 1.211), ((256, 8, 8, 6), 32, 512, 1.218),
            ((192, 6, 16, 2), 128, 512, 1.228), ((128, 4, 16, 2), 128, 1024, 1.237),
            ((384, 2, 8, 6), 32, 1024, 1.26), ((128, 2, 8, 4), 128, 1024, 1.279),
            ((384, 8, 8, 8), 2, 512, 1.344), ((192, 4, 16, 4), 256, 512, 2.278),
            ((256, 8, 4, 2), 256, 256, 3.289)):
        serie = D.Design.new("series").change(**dict(zip(("width", "heads", "patch", "layers"), v)))
        cabe("series %s, %d de %d" % (v, lote, atras), real, recetas.memory(
            serie, {"batch": lote, "context": atras}, serie.parameters) / 1e9)
    for v, lote, real in (
            ((32, 4, 2, 1, 8), 4, 1.426), ((48, 2, 2, 2, 10), 8, 1.501),
            ((32, 4, 1, 4, 2), 8, 1.579), ((64, 4, 3, 4, 6), 8, 2.502),
            ((48, 4, 2, 4, 4), 16, 2.507), ((48, 2, 3, 2, 8), 16, 2.568),
            ((96, 6, 2, 4, 6), 16, 4.85), ((256, 8, 1, 2, 6), 16, 7.264),
            ((96, 6, 4, 4, 10), 24, 9.343)):
        tabla = D.Design.new("table").change(
            **dict(zip(("width", "heads", "columns", "rows", "context"), v)))
        cabe("tablas %s, %d" % (v, lote), real, recetas.memory(
            tabla, {"batch": lote}, tabla.parameters) / 1e9)
    # ajustes con pocas filas o series por paso: (modo, filas, columnas) y (modo, series, contexto)
    for modo, filas, columnas, real in (
            ("lora", 48, 10, 0.363), ("last", 200, 40, 1.239), ("last", 800, 20, 1.288),
            ("last", 400, 40, 1.302), ("last", 1024, 20, 1.31), ("lora", 64, 20, 1.322),
            ("last", 48, 80, 1.325), ("lora", 64, 5, 1.337), ("lora", 64, 40, 1.338),
            ("lora", 100, 10, 1.531), ("last", 800, 80, 2.371), ("lora", 64, 60, 2.414),
            ("last", 2048, 20, 2.43), ("last", 4096, 10, 2.45), ("lora", 200, 40, 2.531),
            ("lora", 64, 100, 2.535), ("last", 64, 100, 3.378), ("lora", 512, 100, 9.932)):
        cabe("%s, tabla de %d x %d" % (modo, filas, columnas), real, recetas.memory(
            D.Design.tune(r, modo), {"rows": filas, "columns": columnas}, 28_060_107) / 1e9, 2.5)
    for modo, lote, atras, real in (
            ("last", 2, 64, 0.155), ("last", 32, 64, 0.155), ("last", 16, 128, 0.163),
            ("lora", 2, 256, 0.171), ("lora", 8, 256, 0.188), ("lora", 2, 300, 0.205),
            ("lora", 2, 512, 0.213), ("last", 4, 512, 0.222), ("lora", 8, 512, 0.255),
            ("lora", 16, 512, 0.348), ("lora", 64, 128, 0.373), ("lora", 32, 512, 0.516),
            ("last", 32, 1024, 1.195), ("last", 32, 2048, 1.204), ("lora", 16, 2048, 1.213),
            ("lora", 2, 1024, 1.237), ("last", 2, 8192, 1.238), ("lora", 128, 256, 1.246),
            ("last", 256, 512, 1.26), ("lora", 4, 1024, 1.262), ("lora", 2, 4096, 1.347),
            ("lora", 2, 8192, 1.347), ("last", 128, 512, 1.439)):
        cabe("%s, %d series de %d" % (modo, lote, atras), real, recetas.memory(
            types.SimpleNamespace(data=api.SERIES, mode=modo, kind=""),
            {"batch": lote, "context": atras}, 27_937_504) / 1e9)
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
    for prueba in (bucle, puntos, lista, disenos, reserva, recetario, proceso):
        if len(sys.argv) == 1 or prueba.__name__ in sys.argv[1:]:
            print("-", prueba.__name__)
            prueba()
    fin()
