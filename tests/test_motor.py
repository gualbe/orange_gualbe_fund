# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Instalar, comprobar, reparar y borrar el motor, con ruedas falsas y sin red."""
from _util import carpeta, check, fin, lanza

import io
import json
import os
import zipfile

from _falso import Servidor, ficheros_motor, rueda, sha
from orangecontrib.orange_gualbe_fund import api
from orangecontrib.orange_gualbe_fund.core import engine as eng, http

CLAVE = eng.target_key()
todos = ficheros_motor()
A = rueda({n: t for n, t in todos.items() if n.startswith("torch")})
B = rueda({**{n: t for n, t in todos.items() if not n.startswith("torch")},
           "x-1.0.data/scripts/x": "no", "x-1.0.data/purelib/extra/__init__.py": "V = 1\n"})


def bloqueo(**ruedas):
    """Fichero de bloqueo de unas ruedas, y un servidor que las tiene."""
    fichas, urls = {}, {}
    for n, b in ruedas.items():
        url = "https://files.pythonhosted.org/%s.whl" % n
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            puesto = sum(i.file_size for i in z.infolist())
        fichas[n] = {"name": n, "version": "1.0", "url": url, "size": len(b), "sha256": sha(b),
                     "installed": puesto}
        urls[url] = b
    p = os.path.join(carpeta(), "lock.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"minimum": {}, "files": fichas,
                   "targets": {CLAVE: {"base": sorted(ruedas)}}}, f)
    return p, http.Http(Servidor(urls))


# el bloqueo de verdad
real = api.Engine(carpeta())
check(set(real.lock["targets"]) == {"cp3%d-%s" % (v, s) for v in (11, 12) for s in (
    "macos-arm64", "windows-x86_64", "linux-x86_64")}, "sistemas del bloqueo")
usados = {w for t in real.lock["targets"].values() for p in t.values() for w in p}
check(usados == set(real.lock["files"]) and all(
    len(f["sha256"]) == 64 and http.allowed(f["url"]) and f["size"] > 0
    for f in real.lock["files"].values()), "todas las ruedas, con huella y de PyPI")
for clave, partes in real.lock["targets"].items():
    nombres = [real.lock["files"][w]["name"] for w in partes["base"]]
    check(len(set(nombres)) == len(nombres) and {
        "torch", "transformers", "safetensors", "tabicl", "chronos-forecasting", "timm", "peft",
        "xgboost"} <= set(nombres), "%s: %d paquetes, sin repetir" % (clave, len(nombres)))
raro = api.Engine(carpeta(), key="cp39-other-other")
check(raro.status() == api.UNSUPPORTED, "sistema sin motor")
lanza(api.EngineError, raro.plan, "y lo dice", "no engine yet")

lock, red = bloqueo(a=A, b=B)
e = api.Engine(carpeta(), lock)
p = e.plan()
check(p.packages == 2 and p.download == len(A) + len(B) and p.installed > 0 and p.fits,
      "cuánto ocupa, antes de instalar")
check(e.status() == api.MISSING and not os.path.exists(e.folder), "mirarlo no crea nada")
lanza(api.EngineError, e.site_paths, "sin instalar no hay rutas", "not installed")
etapas = []
e.install(http=red, progress=lambda s, d, t: etapas.append((s, d, t)))
check(e.status() == api.READY and e.check() == [], "instalado")
check(list(dict.fromkeys(s for s, _, _ in etapas)) == [eng.DOWNLOADING, eng.INSTALLING,
                                                       eng.CHECKING]
      and all(d <= t for _, d, t in etapas), "progreso por etapas")
sitio = e.site_paths()[0]
check(os.path.exists(os.path.join(sitio, "extra", "__init__.py"))
      and not os.path.exists(os.path.join(sitio, "x-1.0.data")), "purelib sí, programas no")
n = len(red.session.pedidas)
e.install(http=red)
check(len(red.session.pedidas) == n, "instalar otra vez no hace nada")

# dañar y reparar
os.remove(os.path.join(sitio, "torch", "nn.py"))
check(e.check() == ["a"], "encuentra la rueda a la que le falta un fichero")
with open(os.path.join(sitio, "chronos", "__init__.py"), "r+", encoding="utf-8") as f:
    f.write("#")
check(e.repair(http=red) == ["a", "b"] and e.check() == [] and e.status() == api.READY,
      "repara las dos")
os.remove(os.path.join(e.path(), eng.MARK))
check(e.status() == api.DAMAGED, "sin la marca final no vale")
lanza(api.EngineError, e.site_paths, "y no se usa", "repair")
check(e.repair(http=red) == ["a", "b"] and e.status() == api.READY, "se repara de cero")

# en uso y borrar
uso = e.lease()
lanza(api.EngineError, e.remove, "en uso no se borra", "in use")
uso.release()
e.remove()
check(e.status() == api.MISSING and not os.path.exists(e.folder), "borrado")

# versión nueva del bloqueo: la vieja se va cuando la nueva está lista
raiz = carpeta()
api.Engine(raiz, lock).install(http=red)
lock2, red2 = bloqueo(a=A, b=rueda({**{n: t for n, t in todos.items()
                                       if not n.startswith("torch")}, "nuevo.py": ""}))
nuevo = api.Engine(raiz, lock2)
check(nuevo.status() == api.OUTDATED, "motor de otra versión del add-on")
nuevo.install(http=red2)
check(nuevo.status() == api.READY and len(os.listdir(nuevo.folder)) == 1, "se cambia por el nuevo")

# parar o fallar no deja nada que parezca bueno
for etapa in (eng.DOWNLOADING, eng.INSTALLING, eng.CHECKING):
    e, visto = api.Engine(carpeta(), lock), []
    lanza(api.Cancelled, lambda e=e, visto=visto, etapa=etapa: e.install(
        http=red, progress=lambda s, d, t: visto.append(s), should_stop=lambda: etapa in visto),
          "parar en «%s»" % etapa)
    check(e.status() == api.MISSING and not (os.path.isdir(e.folder) and os.listdir(e.folder)),
          "sin restos")
roto, red3 = bloqueo(a=A, b=rueda({**{n: t for n, t in todos.items() if not n.startswith("torch")},
                                   "xgboost/__init__.py": "raise OSError('sin OpenMP')"}))
e = api.Engine(carpeta(), roto)
lanza(api.EngineError, lambda: e.install(http=red3), "una biblioteca que no carga", "sin OpenMP")
check(e.status() == api.MISSING and not os.listdir(e.folder), "no se da por instalado")
mala, red4 = bloqueo(a=A, b=rueda({"../fuera.py": "x"}))
e = api.Engine(carpeta(), mala)
lanza(api.EngineError, lambda: e.install(http=red4), "rueda con rutas fuera", "not valid")
check(not os.path.exists(os.path.join(e.folder, "fuera.py")), "no escribe fuera")
falsa, red5 = bloqueo(a=A, b=B)
red5.session.contenido = {u: b"0" * len(x) for u, x in red5.session.contenido.items()}
e = api.Engine(carpeta(), falsa)
lanza(api.SourceError, lambda: e.install(http=red5), "rueda cambiada en el servidor", "checksum")
check(e.status() == api.MISSING, "no se instala")
vieja_libre, eng.fs.free_space = eng.fs.free_space, lambda p: 10
lanza(api.EngineError, lambda: api.Engine(carpeta(), lock).install(http=red), "sin sitio", "space")
eng.fs.free_space = vieja_libre
fin()
