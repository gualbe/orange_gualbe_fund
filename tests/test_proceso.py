# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""El proceso motor de verdad con bibliotecas falsas: mensajes, errores, muertes y paradas."""
from _util import carpeta, check, fin, lanza

import io
import json
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np

from _falso import safetensors, sitio
from orangecontrib.orange_gualbe_fund import api
from orangecontrib.orange_gualbe_fund.core import adapters, client as cl, protocol
from orangecontrib.orange_gualbe_fund.core.adapters.base import Sizes, check_limits
from orangecontrib.orange_gualbe_fund.core.process import python_executable

LIBRE = {"id": "mit", "name": "MIT", "url": "", "restricted": False, "text_id": None,
         "subject": "a/libre"}


def modelos(raiz, rutas, **kw):
    m = api.Models(raiz)
    m.client = api.Client(m.engine, paths=[rutas], **kw)
    return m


def version(m, adaptador="chronos", tareas=("forecast",), **conf):
    d, rutas = carpeta(), {}
    for n, b in (("model.safetensors", safetensors(a=[1.0])),
                 ("config.json", json.dumps(conf).encode())):
        rutas[n] = os.path.join(d, n)
        with open(rutas[n], "wb") as f:
            f.write(b)
    return m.store.add(api.new_manifest("f", adaptador, tareas, LIBRE), rutas)["id"]


def vivo(pid):
    r = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True,
                       check=False).stdout.strip()
    return bool(r) and not r.startswith("Z")


def espera(condicion, segundos=10):
    fin_ = time.time() + segundos
    while not condicion() and time.time() < fin_:
        time.sleep(.02)
    return condicion()


def padre(raiz, rutas):
    """Un Orange que muere de golpe con el motor calculando."""
    m = modelos(raiz, rutas)
    v = version(m, tarda=60, sordo=True)
    threading.Thread(target=lambda: m.predict_series(v, [api.Series([1, 2, 3.])], 2)).start()
    while not m.client.pid:
        time.sleep(.01)
    print(m.client.pid, flush=True)
    time.sleep(60)


def main():
    # mensajes
    f = io.BytesIO()
    a = {"x": np.arange(6, dtype=np.float32).reshape(2, 3), "vacía": np.zeros((0, 4)),
         "b": np.array([True, False]), "f": np.asfortranarray(np.arange(6.).reshape(2, 3))}
    protocol.write(f, {"type": "p", "n": np.int64(3), "t": (1, "ñ")}, a)
    protocol.write(f, {"type": "q"})
    f.seek(0)
    m1, b = protocol.read(f)
    check(m1 == {"type": "p", "n": 3, "t": [1, "ñ"]} and all(
        np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a), "ida y vuelta")
    check(protocol.read(f)[0]["type"] == "q", "dos mensajes seguidos")
    lanza(EOFError, lambda: protocol.read(f), "fin")
    lanza(TypeError, lambda: protocol.write(io.BytesIO(), {}, {"o": np.array([{}])}),
          "objetos no (nada de pickle)")
    lanza(ValueError, lambda: protocol.write(io.BytesIO(), {"x": float("nan")}), "NaN no es JSON")
    lanza(protocol.ProtocolError,
          lambda: protocol.read(io.BytesIO(b"basura basura basura")), "basura")

    rutas = sitio(carpeta())
    m = modelos(carpeta(), rutas)
    s = [api.Series([1., 2., 3.]), api.Series([[1., 2., 3., 4.], [5., 6., 7., 8.]])]
    r = m.predict_series(version(m, suma=10), s, 2)
    check(np.allclose(r.arrays["prediction"], [[13, 13], [14, 14], [18, 18]])
          and r.arrays["quantiles"].shape == (3, 2, 3) and r.device == "cpu", "predecir")
    check(m.client.pid not in (None, os.getpid()) and "torch" not in sys.modules
          and "chronos" not in sys.modules, "en otro proceso: PyTorch no entra en Orange")
    with open(m.client.log, encoding="utf-8") as g:
        check("mas ruido" in g.read(), "lo que escriben las bibliotecas va al registro")
    pid = m.client.pid
    grande = np.random.default_rng(0).normal(size=(3000, 2000))
    vuelta = m.client.request("sleep", {"seconds": 0}, {"g": grande})
    check(np.array_equal(vuelta.arrays["g"], grande) and m.client.pid == pid,
          "48 MB de ida y vuelta por el mismo proceso")
    cov = api.Series([1., 2., 3.], {"t": [1, 2, 3], "p": [1, 2, 3]}, {"t": [4, 5]})
    check(m.predict_series(version(m), [cov], 2).arrays["prediction"].shape == (1, 2),
          "covariables")
    v, sola, otra = version(m), api.Series([1., 2., 3.]), api.Series([7., 8., 90.])
    pide = lambda s_, **kw: m.predict_series(v, s_, 2, **kw).arrays["quantiles"][0]
    check(np.array_equal(pide([sola]), pide([sola, otra])),
          "una serie sola y acompañada dan lo mismo")
    mezcla = {"options": {"cross_learning": True}}
    check(not np.allclose(pide([sola], **mezcla), pide([sola, otra], **mezcla)),
          "y se pueden mezclar si se pide")
    varias, cargas = [version(m, suma=i) for i in range(4)], []
    for _ in range(3):                     # como al comparar varios modelos por particiones
        for una in varias:
            m.predict_series(una, [sola], 2, progress=lambda e, h, t: cargas.append(h)
                             if e.startswith("Loading") and h else None)
    check(len(cargas) == 4, "cuatro modelos por turnos se cargan una vez cada uno")
    for i in range(4, 9):
        m.predict_series(version(m, suma=i), [sola], 2)
    n = len(m.client.request("status").data["models"])
    check(n == 6, "pero no se acumulan sin límite")

    # errores claros
    P = lambda v, s_=None, h_=2, **kw: m.predict_series(v, s_ or [api.Series([1., 2., 3.])], h_, **kw)
    lanza(api.WorkerError, lambda: P(version(m, falla="se rompió")), "fallo del modelo",
          "ValueError: se rompió")
    lanza(api.WorkerError, lambda: P(version(m, nan=1)), "predicciones que no son números",
          "not numbers")
    lanza(api.WorkerError, lambda: P(v, [api.Series([1., 2.])]), "serie corta", "too short")
    lanza(api.WorkerError, lambda: P(v, [api.Series([np.nan] * 5)]), "serie vacía", "no valid")
    lanza(api.WorkerError, lambda: P(v, h_=0), "horizonte 0", "horizon")
    lanza(api.WorkerError, lambda: P(v, quantiles=[1.5]), "cuantil imposible", "quantiles")
    lanza(api.WorkerError, lambda: P(v, options={"trust_remote_code": True}), "opción que no está",
          "trust_remote_code")
    lanza(api.WorkerError, lambda: P(v, device="gpu"), "GPU pedida y no hay", "no GPU")
    lanza(api.WorkerError, lambda: P(version(m, socket=1)), "el motor no sale a la red",
          "no access to the network")
    lanza(api.ModelError, lambda: m.predict_images(v, ["x.png"]), "un modelo de series no ve fotos")
    lanza(api.ModelError, lambda: P(v, [cov, s[0]]), "covariables distintas", "series 2")
    lanza(api.StoreError, lambda: P("nada"), "versión que no existe")
    check(any("0.1 to 0.9" in str(w) for w in P(v, quantiles=[.01]).warnings),
          "avisa de cuantiles que el modelo no vio")
    check(m.client.pid == pid, "ningún error ha tirado el proceso")
    from orangecontrib.orange_gualbe_fund import i18n
    i18n.set_language("es", persist=False)
    try:
        P(v, h_=0)
    except api.WorkerError as e:
        check(e.text() == "El horizonte debe ser al menos 1.", "los errores del motor se traducen")
    i18n.set_language("en", persist=False)
    danada = version(m, suma=77)
    ruta = m.store.object_path(m.store.get(danada)["files"]["config.json"]["sha256"])
    os.chmod(ruta, 0o644)
    with open(ruta, "r+b") as g:
        g.write(b"[")
    lanza(api.WorkerError, lambda: P(danada), "pesos cambiados en el disco: no se cargan", "damaged")

    # parar y morir
    t = time.time()
    lento = version(m, tarda=30)
    lanza(api.Cancelled, lambda: P(lento, should_stop=lambda: time.time() > t + .5), "parar")
    check(time.time() - t < 2 and m.client.pid == pid, "enseguida y sin cerrar el proceso")
    cl.GRACE, t = .5, time.time()
    sordo = version(m, tarda=30, sordo=True)
    lanza(api.Cancelled, lambda: P(sordo, should_stop=lambda: time.time() > t + .3), "no hace caso")
    check(time.time() - t < 3 and espera(lambda: not vivo(pid)), "se cierra a la fuerza")
    check(P(v).arrays["prediction"][0, 0] == 3, "y la siguiente petición funciona")
    lanza(api.WorkerDied, lambda: P(version(m, muere=1)), "se muere solo", "exit code 7")
    check(P(v).arrays["prediction"][0, 0] == 3, "y la siguiente petición funciona")
    if os.name != "nt":
        threading.Timer(.5, lambda: os.kill(m.client.pid, signal.SIGKILL)).start()
        lanza(api.WorkerDied, lambda: P(sordo), "lo mata el sistema", "SIGKILL")
        check(P(v).arrays["prediction"][0, 0] == 3, "y la siguiente petición funciona")
    def rompe(*_):
        raise ZeroDivisionError

    lanza(ZeroDivisionError, lambda: P(version(m, tarda=30), progress=rompe), "falla quien pide")
    t = time.time()
    check(P(v).arrays["prediction"][0, 0] == 3 and time.time() - t < 5,
          "y no deja el motor ocupado")
    res = []
    hilos = [threading.Thread(target=lambda i=i: res.append(
        P(v, [api.Series([0, 0, float(i)])]).arrays["prediction"][0, 0] == i)) for i in range(6)]
    [h.start() for h in hilos] and [h.join() for h in hilos]
    check(res == [True] * 6, "seis hilos a la vez, cada uno con su respuesta")
    pid = m.client.pid
    m.close()
    check(not vivo(pid) and not os.listdir(os.path.join(m.store.root, "tmp"))
          and not os.listdir(os.path.join(m.store.root, "leases")), "al cerrar no queda nada")
    m.client.idle = .3
    P(v)
    pid = m.client.pid
    check(espera(lambda: not vivo(pid)) and P(v).arrays["prediction"][0, 0] == 3,
          "sin uso se cierra solo, y vuelve cuando hace falta")
    m.close()
    if os.name != "nt":
        p = subprocess.Popen([python_executable(), os.path.abspath(__file__), carpeta(), rutas],
                             stdout=subprocess.PIPE, text=True)
        pid = int(p.stdout.readline())
        time.sleep(1)
        antes = vivo(pid)
        p.kill()
        p.wait()
        check(antes and espera(lambda: not vivo(pid)), "si Orange muere, el motor también")
    malo = api.Client(m.engine, paths=[carpeta()])
    lanza(api.WorkerDied, lambda: malo.request("status"), "motor sin paquetes", "numpy")

    # límites, sin motor
    ch = adapters.get("chronos")
    av = check_limits(ch, {"max_context": 10, "max_horizon": 5}, Sizes(context=11, horizon=5))
    check(len(av) == 1 and "10" in str(av[0]), "avisa de lo que se sale de lo recomendado")
    lanza(api.ModelError, lambda: check_limits(adapters.get("tabfm"), {"max_classes": 10},
                                               Sizes(classes=11)), "límite que no se puede pasar")
    x = {"target/0": np.zeros((1, 10 ** 6))}
    check(not ch.can_use("mps", {"generation": 3}) and ch.can_use("mps", {"generation": 2}) and
          ch.can_use("cuda", {"generation": 3}) and ch.wants_gpu("mps", {"generation": 2}, {}, x),
          "Chronos-3 va al procesador en Mac")
    tabla = lambda n_: {"X_train": np.zeros((n_, 10)), "X_test": np.zeros((10, 10))}
    check(adapters.get("tabfm").wants_gpu("mps", {}, {}, tabla(100)),
          "TabFM, siempre en la GPU: en el procesador tarda 25 veces más")
    check(not adapters.get("tabicl").wants_gpu("mps", {}, {}, tabla(100)) and
          adapters.get("tabicl").wants_gpu("mps", {}, {}, tabla(9000)),
          "tablas pequeñas al procesador, grandes a la GPU")
    lanza(api.ModelError, lambda: adapters.get("nuevo"), "adaptador de otra versión", "newer")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        padre(*sys.argv[1:])
    else:
        main()
        fin()
