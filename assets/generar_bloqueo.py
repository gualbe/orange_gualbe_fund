# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Genera ``core/engine.lock.json``: los paquetes del motor, con versión, tamaño y huella.

    ~/.venvs/orange-addons-tools/bin/python assets/generar_bloqueo.py <ruta de uv>

Resuelve con uv para cada sistema y cada Python, con las mismas versiones en todos, y elige la
rueda de cada paquete. No descarga las ruedas: de cada una lee solo su índice, para saber
cuánto ocupa instalada. Después de cambiarlo hay que pasar ``assets/verificar_motor.py``.

Las versiones que ya están en el bloqueo se conservan, para que añadir un paquete no cambie los
demás. Con ``--actualizar`` se resuelven todas de nuevo.
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from packaging import tags
from packaging.utils import canonicalize_name, parse_wheel_filename

DESTINO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "orangecontrib",
                       "orange_gualbe_fund", "core", "engine.lock.json")
BASE = ["torch==2.16.0", "torchvision", "transformers==5.27.1", "safetensors", "tabicl==2.2.1",
        "chronos-forecasting==3.0.0", "timm==1.0.32", "peft==0.22.0", "timesfm==3.0.2",
        "tabfm==1.0.1", "xgboost", "pi-heif==1.4.0"]
EXTRAS = {"tabpfn": ["tabpfn==10.5.0"]}
PYTHON = ("3.11", "3.12")
MANYLINUX = ["manylinux_2_%d_x86_64" % n for n in range(28, 4, -1)] + [
    "manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
SISTEMAS = {
    "macos-arm64": ("aarch64-apple-darwin", list(tags.mac_platforms((14, 0), "arm64"))),
    "windows-x86_64": ("x86_64-pc-windows-msvc", ["win_amd64"]),
    "linux-x86_64": ("x86_64-manylinux_2_28", MANYLINUX)}
MINIMO = {"macos-arm64": [14, 0]}


class Remoto(io.RawIOBase):
    """Fichero remoto leído por trozos: a zipfile le basta con el final."""

    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, n, de=0):
        self.pos = n + (0, self.pos, self.size)[de]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        r = urllib.request.Request(self.url, headers={
            "Range": "bytes=%d-%d" % (self.pos, self.pos + n - 1)})
        with urllib.request.urlopen(r, timeout=60) as f:
            data = f.read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def instalado(rueda):
    f = io.BufferedReader(Remoto(rueda["url"], rueda["size"]), 1 << 17)
    with zipfile.ZipFile(f) as z:
        return sum(i.file_size for i in z.infolist())


def resuelve(uv, carpeta, paquetes, python, plataforma, restricciones=None):
    entrada = os.path.join(carpeta, "entrada.in")
    salida = os.path.join(carpeta, "pylock.toml")
    with open(entrada, "w") as f:
        f.write("\n".join(paquetes))
    if os.path.exists(salida):
        os.remove(salida)
    orden = [uv, "pip", "compile", entrada, "--python-version", python, "--python-platform",
             plataforma, "--only-binary", ":all:", "--format", "pylock.toml", "-o", salida]
    if restricciones:
        orden += ["-c", restricciones]
    subprocess.run(orden, check=True, capture_output=True, text=True,
                   env=dict(os.environ, MACOSX_DEPLOYMENT_TARGET="14.0"))
    with open(salida, "rb") as f:
        return tomllib.load(f)["packages"]


def elige(paquete, python, plataformas):
    v = tuple(int(n) for n in python.split("."))
    orden = {t: n for n, t in enumerate(
        list(tags.cpython_tags(v, platforms=plataformas))
        + list(tags.compatible_tags(v, "cp%d%d" % v, plataformas)))}
    ruedas = []
    for w in paquete["wheels"]:
        nombre = w["url"].rsplit("/", 1)[1]
        puestos = [orden[t] for t in parse_wheel_filename(nombre)[3] if t in orden]
        if puestos:
            ruedas.append((min(puestos), nombre, w))
    return min(ruedas)[1:]


def fijadas():
    """Las versiones del bloqueo actual."""
    with open(DESTINO, encoding="utf-8") as f:
        return sorted({"%s==%s" % (p["name"], p["version"])
                       for p in json.load(f)["files"].values()})


def main(uv, actualizar=False):
    todo = BASE + [p for v in EXTRAS.values() for p in v]
    ficheros, objetivos = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        restr = os.path.join(tmp, "restricciones.txt")
        antes = None
        if not actualizar:
            antes = os.path.join(tmp, "antes.txt")
            with open(antes, "w") as f:
                f.write("\n".join(fijadas()))
        # las versiones de la primera valen para todas
        primera = resuelve(uv, tmp, todo, PYTHON[0], SISTEMAS["macos-arm64"][0], antes)
        with open(restr, "w") as f:
            f.write("\n".join(["%s==%s" % (p["name"], p["version"]) for p in primera]
                              + ([] if actualizar else [
                                  v for v in fijadas() if v.split("==")[0] not in
                                  {canonicalize_name(p["name"]) for p in primera}])))
        for sistema, (plataforma, etiquetas) in SISTEMAS.items():
            for python in PYTHON:
                partes, base = {}, set()
                for parte, paquetes in {"base": BASE, **EXTRAS}.items():
                    lista = []
                    for p in resuelve(uv, tmp, paquetes if parte == "base" else BASE + paquetes,
                                      python, plataforma, restr):
                        nombre, w = elige(p, python, etiquetas)
                        if nombre in base:
                            continue
                        ficheros[nombre] = {
                            "name": canonicalize_name(p["name"]), "version": p["version"],
                            "url": w["url"], "size": w["size"],
                            "sha256": w["hashes"]["sha256"]}
                        lista.append(nombre)
                    if parte == "base":
                        base = set(lista)
                    partes[parte] = sorted(lista)
                objetivos["cp%s-%s" % (python.replace(".", ""), sistema)] = partes
    with ThreadPoolExecutor(8) as hilos:
        for f, n in zip(ficheros.values(), hilos.map(instalado, ficheros.values())):
            f["installed"] = n
    with open(DESTINO, "w", encoding="utf-8") as f:
        json.dump({"format": 1, "updated": date.today().isoformat(), "minimum": MINIMO,
                   "targets": objetivos, "files": dict(sorted(ficheros.items()))}, f, indent=1)
        f.write("\n")
    for k, partes in objetivos.items():
        for parte, lista in partes.items():
            print("%-22s %-7s %3d paquetes %6.0f MB, instalados %6.0f MB" % (
                k, parte, len(lista), sum(ficheros[n]["size"] for n in lista) / 1e6,
                sum(ficheros[n]["installed"] for n in lista) / 1e6))


if __name__ == "__main__":
    main(sys.argv[1], "--actualizar" in sys.argv[2:])
