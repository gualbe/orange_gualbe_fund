# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Entrenar con el motor y los modelos de verdad.

    PYTHONNOUSERSITE=1 /Applications/Orange.app/Contents/MacOS/python \\
        assets/verificar_entrenar.py <carpeta> [parte…]

La carpeta es la de ``verificar_motor.py``, ya preparada. No usa la red. Hay que repetirlo con el
Python de Orange-Gualbe.app. Partes, que se pueden lanzar a la vez (salvo si se quieren los
tiempos, que entonces se estorban):

``formulas``                 los parámetros que calcula Model Designer, contra las redes
``medir:<caso>``             un entrenamiento entero, con su tiempo, memoria y antes y después
``cortar:<caso>:<cpu|gpu>``  lo mismo sin parar, pausado y matado de golpe: tiene que salir igual
``usar``                     la versión, en Learner, Test & Score, Evaluation, zip y borrado
``raros``                    disco lleno, imágenes rotas y más clases de las que admite

Casos: ``<datos>/<modo>[/tamaño, red o "grande"]``. Datos: ``corazon``, ``casas``, ``series``, ``digitos`` y
``nada``. Modos: ``lora``, ``last`` y ``scratch``.
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
warnings.simplefilter("ignore")
sys.path[:0] = [os.path.join(AQUI, "..", "tests"), AQUI]
from _util import check, fin, lanza                                              # noqa: E402

import numpy as np                                                               # noqa: E402
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table      # noqa: E402
from orangecontrib.orange_gualbe_fund import api, evaluate, fitting, images      # noqa: E402
from orangecontrib.orange_gualbe_fund import runtime                             # noqa: E402
from orangecontrib.orange_gualbe_fund.core import safetensors                    # noqa: E402
from orangecontrib.orange_gualbe_fund.core import engine as eng                  # noqa: E402
from orangecontrib.orange_gualbe_fund.core.design import Design                  # noqa: E402
from orangecontrib.orange_gualbe_fund.core.process import python_executable      # noqa: E402
from orangecontrib.orange_gualbe_fund.core.reference import ModelRef             # noqa: E402
from orangecontrib.orange_gualbe_fund.learner import FoundationLearner           # noqa: E402

RAIZ = os.path.abspath(sys.argv[1])
BASES = {"table": "tabiclv2", "series": "chronos-2-small", "image": "dinov2-small"}
TODO = ["formulas", "medir:corazon/lora", "medir:corazon/last", "medir:casas/lora",
        "medir:casas/last", "medir:series/lora", "medir:series/last", "medir:digitos/lora",
        "medir:digitos/last", "medir:corazon/scratch", "medir:series/scratch",
        "medir:digitos/scratch", "medir:digitos/scratch/transformer"] + [
            "cortar:%s:%s" % (c, d) for d in ("cpu", "gpu") for c in (
                "corazon/lora", "casas/last", "series/lora", "digitos/lora", "corazon/scratch",
                "series/scratch", "digitos/scratch")] + [
                "cortar:%s:gpu" % c for c in ("digitos/scratch/transformer/grande", "casas/scratch",
                                              "casas/lora")] + ["usar", "raros"]


# -- datos y entrenamientos ------------------------------------------------------------------

def digitos(n=600):
    """Los dígitos de scikit-learn, como una carpeta de fotos."""
    from PIL import Image
    from sklearn.datasets import load_digits
    d, base = load_digits(), os.path.join(TMP, "digitos")
    for i in range(n):
        f = os.path.join(base, str(d.target[i]))
        os.makedirs(f, exist_ok=True)
        Image.fromarray((d.images[i] * 15).astype("u1")).resize((64, 64)).save(
            os.path.join(f, "%d.png" % i))
    return images.read_folder(base)


def series(cuantas=12, n=300):
    """Ventas inventadas: semana, tendencia, un pico por serie y ruido."""
    g, t = np.random.default_rng(1), np.arange(n)
    x = [20 + 3 * np.sin(2 * np.pi * t / 7 + i) + 8 * (t % 7 == i % 7)
         + np.cumsum(g.normal(size=n)) * .1 + g.normal(size=n) * .5 for i in range(cuantas)]
    return Table.from_numpy(Domain([ContinuousVariable("s%d" % i) for i in range(cuantas)]),
                            np.column_stack(x))


def prepara(caso, disp="auto", **receta):
    """``Fitting`` de un caso."""
    datos, modo, *mas = caso.split("/")
    kind = {"corazon": "table", "casas": "table", "nada": "table", "series": "series",
            "digitos": "image"}[datos]
    data = {"corazon": lambda: Table("heart_disease"), "casas": lambda: Table("housing"),
            "series": series, "digitos": digitos, "nada": lambda: None}[datos]()
    if modo == "scratch":
        red = next((x for x in mas if x in api.KINDS), "convolution" if kind == "image" else kind)
        d = Design.new(red, next((x for x in mas if x in api.SIZES), "mini"),
                       api.REGRESSION if datos == "casas" else "")
        if "grande" in mas:                          # pasa de los 2 GB de reserva en la GPU
            d = d.change(size=160, patch=8, width=256, heads=8, layers=8)
    else:
        clave = next((x for x in mas if x), BASES[kind])
        d = Design.tune(ModelRef.of_entry(M.catalog.get(clave)), modo)
    mas = dict(targets=tuple("s%d" % i for i in range(12)), horizon=14) if kind == "series" else {}
    return fitting.Fitting.make(d, data, fitting.Setup(device=disp, recipe=tuple(receta.items()),
                                                       **mas))


def pesos(manifiesto):
    out = {}
    for n, f in M.store.spec(manifiesto["id"])["files"].items():
        if n.endswith(".safetensors"):
            out.update(safetensors.load(f["path"])[0])
    delta = M.store.spec(manifiesto["id"])["delta"]
    for n, f in (delta or {}).items():
        if n.endswith(".safetensors"):
            out.update({"d/" + k: v for k, v in safetensors.load(f["path"])[0].items()})
    return out


def distancia(a, b):
    """``(mayor, proporción)``: lo que se separan dos modelos."""
    assert set(a) == set(b) and a
    resta = [a[k].astype(float) - b[k] for k in a]
    return (max(float(np.abs(r).max()) for r in resta if r.size), float(np.sqrt(
        sum((r ** 2).sum() for r in resta) / sum((a[k].astype(float) ** 2).sum() for k in a))))


def olvida(manifiesto):
    if manifiesto is not None:
        M.store.delete(manifiesto["id"])


# -- partes ----------------------------------------------------------------------------------

def formulas():
    r = subprocess.run([python_executable(), "-I", "-S", "-W", "ignore",
                        os.path.join(AQUI, "_formulas.py"), os.path.join(M.engine.path(), "site")],
                       capture_output=True, text=True, check=False)
    print(r.stdout)
    check(r.returncode == 0 and "0 mal" in r.stdout, "los parámetros salen iguales que en las redes "
          + r.stderr[-500:])


def medir(caso):
    f = prepara(caso)
    t = f.run()
    r = f.measure(t.manifest)
    print("     %-28s %s | %d pasos, mejor el %d | %.1f s, %.2f GB" % (
        caso, t.device, t.step, t.best, t.seconds, t.gpu_bytes / 1e9), flush=True)
    if r is not None:
        for fila in r.outcome().rows:
            print("        %-32s %s %s" % (fila.who.name, {
                k: round(v, 4) for k, v in fila.metrics.items() if k in (
                    "auc", "logloss", "rmse", "mase")}, fila.failure or ""), flush=True)
        g = r.gain()
        if g is not None:
            print("        ganancia sobre el de antes %.4f [%.4f, %.4f], p = %.3f" % (
                g.value, g.low, g.high, g.p))
    check(t.history and np.isfinite([h["value"] for h in t.history]).all(), "%s, entero" % caso)
    olvida(t.manifest)


def cortar(caso, disp):
    """Lo mismo dos veces sin parar, y una pausada y luego matada de golpe.

    Tiene que salir igual hasta el último decimal, en el procesador y en la GPU. No vale admitir
    una diferencia pequeña: en series desde cero, 5e-7 a los 200 pasos era 0,5 a los 3.000 (ver
    ``tuning._repeatable``). Por eso conviene pasarlo también con ``--pasos=3000``.
    """
    pasos = {"corazon/scratch": 24, "series/scratch": 200, "digitos/scratch": 120}.get(caso, 40)
    if disp == "cpu" and caso == "digitos/lora":
        pasos = 16
    pasos = LARGO or pasos
    receta = dict(steps=pasos, every=max(2, pasos // 8))
    if caso.startswith("corazon/scratch"):
        receta["batch"] = 4
    f = prepara(caso, disp, **receta)
    entero = f.run()
    a = entero.manifest
    if a is None:
        print("     %s no mejora: se compara la curva" % caso)
    antes = pesos(a) if a else None
    olvida(a)
    otra = f.run()
    repetir = distancia(antes, pesos(otra.manifest)) if a else (0., 0.)
    olvida(otra.manifest)

    # pausa
    pausado = [0]
    try:
        f.run(on_event=lambda e: pausado.__setitem__(0, e["step"]),
              should_stop=lambda: pausado[0] >= pasos // 3)
        check(False, "tenía que pausarse")
    except api.Cancelled:
        pass
    trabajo = f.paused()
    # apagón
    clientes, otro = [], M.client.another
    M.client.another = lambda *a, **k: clientes.append(otro(*a, **k)) or clientes[-1]
    muerto = [0]

    def apaga(e):
        if e["step"] >= 2 * pasos // 3 and not muerto[0]:
            muerto[0] = e["step"]
            os.kill(clientes[-1]._process.pid, signal.SIGKILL)   # pylint: disable=protected-access
    try:
        f.run(on_event=apaga)
        muerto[0] = -1
    except api.ModelError:
        pass
    except Exception as e:  # pylint: disable=broad-except
        print("     muere con", type(e).__name__)
    finally:
        del M.client.another
    vuelve = []
    fin_ = f.run(on_event=lambda e: vuelve.append(e["step"]))
    seguir = distancia(antes, pesos(fin_.manifest)) if a and fin_.manifest else (0., 0.)
    olvida(fin_.manifest)
    curva = max((abs(x["value"] - y["value"]) / max(1e-12, abs(x["value"]))
                 for x, y in zip(entero.history, fin_.history)), default=0.)
    print("     %-18s %s, %d pasos | pausa en %d, muere en %d, sigue desde %d | repetir %.1e, "
          "seguir %.1e, curva %.1e" % (caso, entero.device, pasos, trabajo.step if trabajo else -1,
                                       muerto[0], vuelve[0], repetir[1], seguir[1], curva), flush=True)
    check(trabajo is not None and trabajo.step >= pasos // 3 and muerto[0] > 0 and vuelve[0] > 0
          and len(fin_.history) == len(entero.history) and bool(a) == bool(fin_.manifest),
          "%s en %s: se corta dos veces y sigue" % (caso, disp))
    check(repetir[1] == seguir[1] == curva == 0., "y sale lo mismo")


def usar():
    from Orange.classification import MajorityLearner
    from Orange.evaluation import AUC, CrossValidation
    f = prepara("corazon/lora", steps=40, every=5)
    t = f.run()
    if t.manifest is None:
        f = prepara("corazon/last", steps=40, every=5)
        t = f.run()
    v = ModelRef.of_manifest(t.manifest, M.catalog)
    fuera, todo = f.held_out(), Table("heart_disease")
    dentro = todo[f.parts != 2]
    p = FoundationLearner(v)(dentro)(fuera, 1)
    check(p.shape == (len(fuera), 2) and np.allclose(p.sum(1), 1), "Learner, con lo apartado")
    lanza(api.ModelError, lambda: FoundationLearner(v)(dentro)(dentro[:60]),
          "y se niega con lo que ya ha visto")
    r = CrossValidation(k=3)(todo, [FoundationLearner(v), MajorityLearner()])
    check(r.failed[0] is not None and not r.failed[1], "Test & Score no da una cifra engañosa: %s"
          % str(r.failed[0])[:90])
    e = evaluate.Evaluation(evaluate.Plan.make("table", todo, evaluate.Setup(folds=3, repeats=1)), [v])
    check(e.seen(v).verdict == "yes", "Evaluation lo dice")
    zip_ = os.path.join(TMP, "mio.fundmodel")
    M.export_version(v.version, zip_)
    print("     el zip pesa %.1f MB" % (os.path.getsize(zip_) / 1e6))
    with tempfile.TemporaryDirectory(dir=TMP) as otra:
        os.symlink(os.path.join(RAIZ, "engine"), os.path.join(otra, "engine"))
        n = api.Models(otra)
        try:
            n.import_version(zip_)
            nueva = ModelRef.of_manifest(n.store.versions(kind="own")[0], n.catalog)
            runtime.use(n)
            q = FoundationLearner(nueva)(dentro)(fuera, 1)
            check(np.allclose(q, p, atol=1e-6), "exportado e importado, predice lo mismo")
        finally:
            n.close()
            runtime.use(M)
    lanza(Exception, lambda: M.store.delete(t.manifest["base"]), "no se borra la base que usa")
    olvida(t.manifest)
    check(M.store.get(M.catalog.get("tabiclv2").version_id) is not None, "sin tocar la base")


def raros():
    # más clases de las que lee TabICL de una vez
    g = np.random.default_rng(0)
    y = np.repeat(np.arange(14), 30)
    x = np.column_stack([y + g.normal(size=len(y)), g.normal(size=len(y)), np.full(len(y), 3.)])
    x[::9, 1] = np.nan
    muchas = Table.from_numpy(Domain([ContinuousVariable(c) for c in "abc"], DiscreteVariable(
        "y", ["c%d" % i for i in range(14)])), x, y.astype(float))
    d = Design.tune(ModelRef.of_entry(M.catalog.get("tabiclv2")), "lora")
    try:
        t = fitting.Fitting.make(d, muchas, fitting.Setup(recipe=(("steps", 10), ("every", 5)))).run()
        check(True, "14 clases, huecos y una columna constante: %s" % [h["value"] for h in t.history])
        olvida(t.manifest)
    except api.ModelError as e:
        check(True, "14 clases: se dice «%s»" % e)
    # objetivo enorme
    casas = Table("housing").copy()
    with casas.unlocked():
        casas.Y[:] = casas.Y * 1e12
    t = fitting.Fitting.make(d, casas, fitting.Setup(recipe=(("steps", 10), ("every", 5)))).run()
    check(all(np.isfinite(h["value"]) for h in t.history), "un objetivo de 10^13")
    olvida(t.manifest)
    # las imágenes más pequeñas: a una red convolucional le llegan al final reducidas a un punto
    fotos = digitos(200)
    for red, cambios in (("convolution", dict(size=32, width=16, blocks=1)),
                         ("convolution", dict(size=32, width=48, blocks=2)),
                         ("transformer", dict(size=32))):
        t = fitting.Fitting.make(Design.new(red).change(**cambios), fotos, fitting.Setup(
            recipe=(("steps", 20), ("every", 10)))).run()
        check(t.step == 20 and all(np.isfinite(h["value"]) for h in t.history),
              "%s %s: %s" % (red, cambios, [round(h["value"], 3) for h in t.history]))
        olvida(t.manifest)
    # fotos rotas
    base = os.path.join(TMP, "digitos")
    for n in (3, 17, 40):
        ruta = next(os.path.join(r, "%d.png" % n) for r, _, fs in os.walk(base) if "%d.png" % n in fs)
        with open(ruta, "wb") as f:
            f.write(b"\x89PNG roto")
    f = fitting.Fitting.make(Design.new("convolution"), fotos, fitting.Setup(
        recipe=(("steps", 20), ("every", 10))))
    print("     notas:", [str(n) for n in f.notes])
    t = f.run()
    check(t.step == 20 and any("cannot be" in str(w) or "3" in str(w)
                               for w in list(t.warnings) + f.notes), "tres fotos rotas: se dice y sigue %s"
          % [str(w) for w in t.warnings])
    olvida(t.manifest)


if __name__ == "__main__":
    TMP = tempfile.mkdtemp(prefix="fund-entrenar-")
    LARGO = next((int(a[8:]) for a in sys.argv if a.startswith("--pasos=")), 0)
    M = api.Models(RAIZ)
    runtime.use(M)
    try:
        for parte in [a for a in sys.argv[2:] if not a.startswith("--")] or TODO:
            nombre, *args = parte.split(":")
            t0 = time.time()
            print("#### %s, %s" % (parte, eng.target_key()), flush=True)
            {"formulas": formulas, "medir": medir, "cortar": cortar, "usar": usar,
             "raros": raros}[nombre](*args)
            print("     (%.0f s)" % (time.time() - t0), flush=True)
    finally:
        M.close()
        shutil.rmtree(TMP, ignore_errors=True)
    fin()
