# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Comprobaciones con el motor y los modelos de verdad. Usa la red y unos 6 GB de disco.

    PYTHONNOUSERSITE=1 /Applications/Orange.app/Contents/MacOS/python \\
        assets/verificar_motor.py <carpeta> [preparar] [ciclo] [proceso] [modelos] [zip]

Hay que repetirlo con el Python de Orange-Gualbe.app; la carpeta puede ser la misma y sirve para
las siguientes veces. ``preparar`` va primero (instala el motor y baja los modelos libres); las
demás partes no dependen entre sí y se pueden lanzar a la vez. No toca el almacén del usuario ni
descarga ningún modelo de uso restringido.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(AQUI, "..", "tests"))
from _util import check, fin, lanza                                              # noqa: E402

import numpy as np                                                               # noqa: E402
from orangecontrib.orange_gualbe_fund import api                                 # noqa: E402
from orangecontrib.orange_gualbe_fund.core import engine as eng                  # noqa: E402
from orangecontrib.orange_gualbe_fund.core.process import python_executable      # noqa: E402

RAIZ = os.path.abspath(sys.argv[1])
CLAVE = eng.target_key()
LIBRES = ("tabiclv2", "chronos-2-small", "chronos-3-mini", "dinov2-small", "mobilenetv4-small",
          "siglip2-base")
CKPT = {"clasificador.ckpt": "tabicl-classifier-v2-20260212.ckpt",
        "regresor.ckpt": "tabicl-regressor-v2-20260212.ckpt"}


def sitios(motor):
    return [os.path.join(motor.path(), "site")]


def ficheros(modelos, clave):
    """Carpeta con los ficheros de una versión con su nombre, como la daría Hugging Face."""
    ruta = os.path.join(TMP, clave)
    for nombre, f in modelos.store.spec(VERSION[clave])["files"].items():
        os.makedirs(os.path.dirname(os.path.join(ruta, nombre)), exist_ok=True)
        os.symlink(f["path"], os.path.join(ruta, nombre))
    return ruta


def lanzar(guion, *args):
    r = subprocess.run([python_executable(), "-I", "-S", "-W", "ignore",
                        os.path.join(AQUI, guion), *args], capture_output=True, text=True,
                       env=dict(os.environ, HF_HUB_OFFLINE="1"), check=False)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])


def preparar():
    m = api.Models(RAIZ)
    t = time.time()
    if m.engine.status() != api.READY:
        m.engine.install()
        print("motor instalado en %.0f s" % (time.time() - t))
    for k in LIBRES:
        m.download(m.catalog.get(k))
    entrada = m.catalog.get("tabiclv2")
    for destino, origen in CKPT.items():           # los originales, para la comparación
        f = next(f for f in entrada.files if f.path == origen)
        m.http.download(entrada.url(f), os.path.join(RAIZ, "originales", destino), f.size, f.digest)
    m.close()
    check(m.engine.status() == api.READY, "motor listo en %s" % CLAVE)


# -- instalar, comprobar, reparar, cancelar y borrar ----------------------------------------

def ciclo():
    base = os.path.join(TMP, "ciclo")
    e = api.Engine(base)
    check(e.status() == api.MISSING, "sin instalar")

    def para_en(etapa, parte):
        visto = [False]

        def progreso(s, hecho, total):
            visto[0] = visto[0] or (s == etapa and hecho >= parte * total)
        return progreso, lambda: visto[0]
    for etapa, parte in ((eng.DOWNLOADING, .3), (eng.INSTALLING, .5), (eng.CHECKING, 0)):
        progreso, parar = para_en(etapa, parte)
        t = time.time()
        lanza(api.Cancelled, lambda p=progreso, s=parar: e.install(progress=p, should_stop=s),
              "cancelar en «%s»" % etapa)
        restos = os.listdir(e.folder) if os.path.isdir(e.folder) else []
        check(e.status() == api.MISSING and not restos,
              "sin restos tras cancelar en «%s» (%.1f s) %s" % (etapa, time.time() - t, restos))
    t = time.time()
    e.install()
    check(e.status() == api.READY and e.check() == [], "instalado en %.1f s" % (time.time() - t))
    check(not os.listdir(os.path.join(base, "downloads")), "las ruedas se borran al terminar")
    sitio = sitios(e)[0]
    os.remove(os.path.join(sitio, "safetensors", "torch.py"))
    with open(os.path.join(sitio, "timm", "version.py"), "a", encoding="utf-8") as f:
        f.write("#")
    malas = e.check()
    check(len(malas) == 2, "comprobar encuentra el fichero borrado y el cambiado: %s" % [
        w.split("-")[0] for w in malas])
    t = time.time()
    check(sorted(e.repair()) == sorted(malas) and e.check() == [] and e.status() == api.READY,
          "reparado en %.1f s" % (time.time() - t))
    with api.Client(e) as c:
        check("cpu" in c.request("probe", {"part": "base"}).data["devices"],
              "funciona tras reparar")
        lanza(api.EngineError, e.remove, "no se borra mientras se usa", "in use")
    e.remove()
    check(e.status() == api.MISSING and not os.path.exists(e.folder), "borrado")


# -- muertes del proceso ---------------------------------------------------------------------

def vivo(pid):
    r = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True,
                       check=False)
    return bool(r.stdout.strip()) and not r.stdout.strip().startswith("Z")


def espera(condicion, segundos=10):
    fin_ = time.time() + segundos
    while not condicion() and time.time() < fin_:
        time.sleep(.05)
    return condicion()


def grande():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6000, 60))
    return x, (x[:, 0] > 0).astype(int), rng.normal(size=(6000, 60))


def proceso():
    m = api.Models(RAIZ)
    v = VERSION["tabiclv2"]
    x, y, n = grande()
    pide = lambda **kw: m.predict_table(v, x, y, n, "classification", classes=2, device="cpu",
                                        **kw)
    pocas = lambda: m.predict_table(v, x[:200], y[:200], n[:5], "classification", classes=2)
    antes = pocas()
    pid = m.client.pid
    threading.Timer(3, lambda: os.kill(pid, 9)).start()
    lanza(api.WorkerDied, pide, "matarlo durante una predicción da un error claro", "SIGKILL")
    t = time.time()
    despues = pocas()
    check(m.client.pid not in (None, pid) and np.allclose(antes.arrays["proba"],
                                                          despues.arrays["proba"], atol=1e-6),
          "la siguiente llamada funciona, con otro proceso, y da lo mismo (%.1f s)" % (
              time.time() - t))
    pid, t = m.client.pid, time.time()
    parar = lambda: time.time() > t + 3
    lanza(api.Cancelled, lambda: pide(should_stop=parar), "cancelar una predicción")
    print("     tarda %.2f s en parar; mismo proceso: %s" % (time.time() - t - 3,
                                                             m.client.pid == pid))
    if m.client.request("probe", {"part": "base"}).data["devices"] != ["cpu"]:
        t = time.time()
        lanza(api.Cancelled, lambda: m.predict_table(
            v, x, y, n, "classification", classes=2, device="gpu", should_stop=lambda:
            time.time() > t + 2.5), "cancelar en la GPU")
        print("     tarda %.2f s en parar" % (time.time() - t - 2.5))
        poca = api.Models(RAIZ, gpu_memory_gb=.3)
        kw = dict(classes=2)
        lanza(api.WorkerError, lambda: poca.predict_table(
            v, x[:2500], y[:2500], n[:500], "classification", device="gpu", **kw),
              "límite de memoria de la GPU", "run out of memory")
        r = poca.predict_table(v, x[:2500], y[:2500], n[:500], "classification", **kw)
        check(r.device == "cpu" and len(r.warnings) == 1,
              "en automático sigue en el procesador y avisa: %s" % [str(w) for w in r.warnings])
        poca.close()
    pid = m.client.pid
    m.close()
    check(espera(lambda: not vivo(pid)), "al cerrar no queda proceso")
    # el padre muere de golpe (kill -9) con el motor calculando
    guion = os.path.join(TMP, "padre.py")
    with open(guion, "w", encoding="utf-8") as f:
        f.write("import sys, threading, time\nsys.argv=['x', %r]\nsys.path.insert(0, %r)\n"
                "import verificar_motor as v\nm = v.api.Models(v.RAIZ)\nx, y, n = v.grande()\n"
                "threading.Thread(target=lambda: m.predict_table(%r, x, y, n, 'classification', "
                "classes=2, device='cpu')).start()\n"
                "while not m.client.pid: time.sleep(.05)\n"
                "print(m.client.pid, flush=True)\ntime.sleep(60)\n" % (RAIZ, AQUI, v))
    padre = subprocess.Popen([sys.executable, guion], stdout=subprocess.PIPE, text=True)
    pid = int(padre.stdout.readline())
    time.sleep(6)
    check(vivo(pid), "el motor está calculando")
    padre.kill()
    padre.wait()
    t = time.time()
    check(espera(lambda: not vivo(pid)), "al morir el padre no queda huérfano (%.2f s)" % (
        time.time() - t))


# -- lo mismo que la biblioteca ----------------------------------------------------------------

def datos():
    rng = np.random.default_rng(7)
    x, n = rng.normal(size=(300, 8)), rng.normal(size=(60, 8))
    f = lambda a: a[:, 0] + a[:, 1] * a[:, 2]
    x[rng.random(x.shape) < .03] = np.nan
    base = np.nan_to_num(x)
    paso = np.arange(260)
    serie = lambda s, k: (10 * s + np.sin(paso[:k] / 12 * 2 * np.pi) * 3
                          + rng.normal(size=k) * .3).astype(np.float32)
    fotos = (rng.random((4, 240, 320, 3)) * 255).astype(np.uint8)
    fotos[1, :, :, 0], fotos[2, 60:180] = 250, 20
    return {"X": x, "N": n, "yr": f(base), "yc": np.digitize(f(base), [-.5, .5]),
            "serie0": serie(1, 236), "serie1": serie(3, 200), "fotos": fotos,
            "cov": np.sin(paso / 7).astype(np.float32),
            "etiquetas": np.array(["a red wall", "a black square", "noise"])}


def por_motor(m, d, disp):
    """Los mismos cálculos que ``_directo.py``, por el proceso motor."""
    out, avisos = {}, []

    def di(clave, a, **nombres):
        avisos.extend(str(w) for w in a.warnings)
        check(a.device == {"gpu": "mps"}.get(disp, disp), "%s en %s, %.1f s" % (
            clave, a.device, a.seconds))
        for k, v in nombres.items():
            out[clave + "/" + k] = a.arrays[v]
        if "proba" in a.arrays:
            desvio = abs(a.arrays["proba"].sum(1) - 1).max()
            check(a.arrays["proba"].dtype == np.float64 and desvio < 1e-14,
                  "%s: las probabilidades suman 1 (± %.0e)" % (clave, desvio))
    kw = dict(device=disp)
    for clave in ("tabicl", "tabfm"):
        v = VERSION[clave]
        di(clave, m.predict_table(v, d["X"], d["yc"], d["N"], "classification", classes=3, **kw),
           proba="proba")
        pide = (.1, .5, .9) if clave == "tabicl" else ()
        di(clave, m.predict_table(v, d["X"], d["yr"], d["N"], "regression", quantiles=pide, **kw),
           media="prediction", **({"cuantiles": "quantiles"} if pide else {}))
    series = [api.Series(d["serie0"]), api.Series(d["serie1"])]
    for clave in ("chronos:2", "chronos:3"):
        if clave == "chronos:3" and disp == "gpu":
            continue                                # float64: solo procesador
        di(clave, m.predict_series(VERSION[clave], series, 24, **kw), cuantiles="quantiles",
           punto="prediction")
        di(clave, m.predict_series(VERSION[clave], [api.Series(
            d["serie0"], {"t": d["cov"][:len(d["serie0"])]}, {"t": d["cov"][-24:]})], 24, **kw),
            covariable="quantiles")
    di("timesfm3", m.predict_series(VERSION["timesfm3"], series, 24,
                                    quantiles=[i / 10 for i in range(1, 10)], **kw),
       cuantiles="quantiles", punto="prediction")
    fotos = list(d["fotos"])
    di("dinov2", m.embed_images(VERSION["dinov2"], fotos, **kw), rasgos="embedding")
    di("siglip", m.predict_images(VERSION["siglip"], fotos, labels=d["etiquetas"], **kw),
       encaje="score")
    for clave in ("timm:mobilenet", "timm:dinov3", "timm:convnextv2"):
        di(clave, m.embed_images(VERSION[clave], fotos, **kw), rasgos="embedding")
        if clave != "timm:dinov3":
            di(clave, m.predict_images(VERSION[clave], fotos, **kw), proba="proba")
    return out, avisos


def modelos():
    # en un almacén propio: los diminutos no se mezclan con los de verdad
    m = api.Models(RAIZ)
    dim = os.path.join(TMP, "diminutos")
    lanzar("_diminutos.py", dim, *sitios(m.engine))
    rutas = {}
    libres = {"tabicl": "tabiclv2", "chronos:2": "chronos-2-small", "chronos:3": "chronos-3-mini",
              "dinov2": "dinov2-small", "siglip": "siglip2-base",
              "timm:mobilenet": "mobilenetv4-small"}
    for clave, modelo in libres.items():
        VERSION[clave] = VERSION[modelo]
        rutas[clave] = ficheros(m, modelo)
    rutas["tabicl"] = os.path.join(RAIZ, "originales")
    aparte = api.Models(os.path.join(TMP, "almacen"))
    lic = {"id": "x", "name": "x", "url": "", "restricted": False, "text_id": None,
           "subject": "prueba"}
    for clave, (adaptador, carpeta, tareas) in {
            "tabfm": ("tabfm", "tabfm", ["classification", "regression"]),
            "timesfm3": ("timesfm3", "timesfm3", ["forecast"]),
            "timm:dinov3": ("timm", "dinov3", ["embedding"]),
            "timm:convnextv2": ("timm", "convnextv2", ["classification", "embedding"])}.items():
        rutas[clave], contenido = os.path.join(dim, carpeta), {}
        copia = os.path.join(TMP, "copia-" + carpeta)
        shutil.copytree(rutas[clave], copia)
        for d, _, nombres in os.walk(copia):
            for n in nombres:
                if n != "README.md":
                    p = os.path.join(d, n)
                    contenido[os.path.relpath(p, copia)] = p
        VERSION[clave] = aparte.store.add(api.new_manifest(carpeta, adaptador, tareas, lic),
                                          contenido)["id"]

    class Dos:
        """Cada versión, en el almacén en el que está; el proceso motor es el mismo."""
        def __getattr__(self, nombre):
            def llama(version, *a, **kw):
                donde = m if version in reales else aparte
                return getattr(donde, nombre)(version, *a, **kw)
            return llama
    reales = {v["id"] for v in m.store.versions()}
    aparte.client = m.client
    d = datos()
    np.savez(os.path.join(TMP, "datos.npz"), **d)
    for disp, tope in (("cpu", 1e-6), ("gpu", 2e-3)):
        torch_ = {"gpu": "mps"}.get(disp, disp)
        usa = {k: r for k, r in rutas.items() if not (disp == "gpu" and k == "chronos:3")}
        salida = os.path.join(TMP, disp + ".npz")
        t = time.time()
        lanzar("_directo.py", os.path.join(TMP, "datos.npz"), salida, torch_, *sitios(m.engine),
               "--", *("%s=%s" % p for p in usa.items()))
        print("== %s (biblioteca directa: %.0f s)" % (disp, time.time() - t))
        mio, avisos = por_motor(Dos(), d, disp)
        directo = dict(np.load(salida))
        check(set(mio) == set(directo), "las mismas salidas %s" % sorted(set(mio) ^ set(directo)))
        for k in sorted(mio):
            a, b = mio[k], directo[k].reshape(mio[k].shape)
            dif = float(np.max(np.abs(a - b)) / max(1e-9, np.max(np.abs(b))))
            # la biblioteca de SigLIP va imagen a imagen, y el motor, por tandas
            check(dif <= (max(tope, 1e-4) if k.startswith("siglip") else tope), "%-26s diferencia relativa máxima %.1e" % (k, dif))
        print("avisos:", sorted(set(avisos)))
    corta, larga = api.Series(d["serie0"][:70]), api.Series(np.tile(d["serie1"], 5))
    for clave in ("chronos:2", "chronos:3"):
        sola, junto = (m.embed_series(VERSION[clave], x, device="cpu").arrays["embedding"][0]
                       for x in ([corta], [corta, larga]))
        check(np.allclose(sola, junto, atol=1e-4 * np.abs(sola).max()),
              "%s: la representación de una serie corta no depende de las demás" % clave)
        sola, junto = (m.predict_series(VERSION[clave], x, 24, device="cpu").arrays["quantiles"][0]
                       for x in ([corta], [corta, larga]))
        dif = np.abs(sola - junto).max() / d["serie0"][:70].std()
        check(dif < 1e-5, "%s: ni su pronóstico (%.0e desviaciones típicas)" % (clave, dif))
    r = m.client.request("status").data
    print("modelos cargados %s, GPU %.0f MB, memoria %.0f MB" % (
        len(r["models"]), r["gpu_bytes"] / 1e6, r["ram_bytes"] / 1e6))
    m.close()


# -- exportar e importar ------------------------------------------------------------------------

def zip_():
    m, otro = api.Models(RAIZ), api.Models(os.path.join(TMP, "otro"))
    d = datos()
    otro.client = m.client                   # otro almacén, el mismo motor
    for clave in ("tabiclv2", "chronos-2-small", "mobilenetv4-small"):
        ruta = os.path.join(TMP, clave + api.EXTENSION)
        m.export_version(VERSION[clave], ruta)
        v = otro.import_version(ruta)
        check(v["id"] == VERSION[clave] and v["licence"]["id"] != "", "%s importado como el "
              "del catálogo" % clave)

        def usa(x, v=v, clave=clave):
            if clave == "tabiclv2":
                return x.predict_table(v["id"], d["X"], d["yc"], d["N"], "classification",
                                       classes=3).arrays["proba"]
            if clave == "chronos-2-small":
                return x.predict_series(v["id"], [api.Series(d["serie0"])], 24).arrays["quantiles"]
            return x.predict_images(v["id"], list(d["fotos"])).arrays["proba"]
        a = usa(m)
        m.client.request("unload")            # que lea de verdad los ficheros importados
        check(np.array_equal(a, usa(otro)), "%s: mismas predicciones tras exportar e importar" %
              clave)
    m.close()


if __name__ == "__main__":
    TMP = tempfile.mkdtemp(prefix="fund-verificar-")
    partes = sys.argv[2:] or ["preparar", "ciclo", "proceso", "modelos", "zip"]
    VERSION = {}
    try:
        for parte in partes:
            print("#### %s, %s" % (parte, CLAVE), flush=True)
            if parte != "preparar":
                cat = api.Catalog()
                VERSION.update({k: cat.get(k).version_id for k in LIBRES})
            {"preparar": preparar, "ciclo": ciclo, "proceso": proceso, "modelos": modelos,
             "zip": zip_}[parte]()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    fin()
