# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Exportar e importar: ida y vuelta, y zips manipulados."""
from _util import carpeta, check, fin, lanza

import copy
import json
import os
import zipfile

from _falso import safetensors, sha
from orangecontrib.orange_gualbe_fund import api
from orangecontrib.orange_gualbe_fund.core import transfer
from orangecontrib.orange_gualbe_fund.core.catalog import Entry, Licence, RemoteFile
from test_almacen import INFORME, LIBRE, NC, pon

a, b = api.Store(carpeta()), api.Store(carpeta())
base = pon(a, "Base", 1, NC, "a-nc-1", kind=api.BASE, state=api.ACTIVE, forbids=["distribution"],
           origin={"source": "huggingface", "repo": "a/nc", "commit": "c" * 40, "key": "nc"})
hija = pon(a, "Ajustada", 2, LIBRE, base=base["id"], seed=3, notes="una nota")
a.add_metrics(hija["id"], INFORME)
ruta = os.path.join(carpeta(), "m" + api.EXTENSION)
avisos = transfer.export_version(a, hija["id"], ruta)
check(len(avisos) == 1 and "share" in str(avisos[0]), "avisa si la licencia no deja compartir")
with zipfile.ZipFile(ruta) as z:
    check(sorted(z.namelist()) == sorted(["manifest.json", "README.txt"] + [
        "files/%s/%s" % (p, n) for p in ("base", "version") for n in hija["files"]]),
        "contenido del zip")
    ficha = z.read("README.txt").decode()
    check("USO RESTRINGIDO" in ficha and "a/nc" in ficha, "la ficha dice origen y licencia")
    BUENO = {n: z.read(n) for n in z.namelist()}

entrada = Entry("nc", "Base", "", "series", ("forecast",), "a/nc", "c" * 40, tuple(
    RemoteFile(n, f["size"], f["sha256"]) for n, f in base["files"].items()),
    Licence("nc", "NC", "", True, "t1"), "chronos", forbids=("distribution",))
conocido = lambda o: entrada if o["repo"] == "a/nc" and o["commit"] == "c" * 40 else None
lanza(api.LicenceError, lambda: transfer.import_version(b, ruta, conocido),
      "importar también pide aceptar las condiciones")
check(b.versions() == [], "y no deja nada")
b.accept(entrada.licence_record())
v = transfer.import_version(b, ruta, conocido)
check(v["files"] == hija["files"] and v["base"] == entrada.version_id and v["seed"] == 3
      and v["notes"] == "una nota" and v["metrics"][0]["metrics"] == {"mae": 1.0}
      and v["licence"]["restricted"] and v["imported"]["id"] == hija["id"]
      and v["state"] == api.VALIDATED, "ida y vuelta de una versión con su base")
check(b.verify(v["id"]) == [] and b.verify(v["base"]) == [], "con el contenido intacto")
check(transfer.import_version(b, ruta, conocido)["id"] == v["id"] and len(b.versions()) == 2,
      "importar dos veces no repite")
sin = os.path.join(carpeta(), "sin.zip")
avisos = transfer.export_version(a, hija["id"], sin, include_base=False)
check(any("Base" in str(w) for w in avisos), "sin la base, avisa")
c = api.Store(carpeta())
c.accept(NC)
lanza(api.StoreError, lambda: transfer.import_version(c, sin), "falta la base", "Base")
check(transfer.import_version(b, sin, conocido)["id"] == v["id"], "con la base allí, vale")


def prueba(que, texto=None, cambia=None, quita=(), pon_=None, manifiesto=None, error=api.StoreError,
           comprime=zipfile.ZIP_STORED, max_bytes=transfer.MAX_BYTES, toca=None, known=conocido):
    """Zip manipulado: se rechaza y no deja nada en el almacén."""
    s = api.Store(carpeta())
    s.accept(NC)
    dentro = {n: x for n, x in BUENO.items() if n not in quita}
    dentro.update(cambia or {})
    if manifiesto:
        m = json.loads(BUENO["manifest.json"])
        manifiesto(m)
        dentro["manifest.json"] = json.dumps(m).encode()
    p = os.path.join(carpeta(), "x.zip")
    with zipfile.ZipFile(p, "w", comprime) as z_:
        for n, x in dentro.items():
            z_.writestr(n, x)
        for n, x in (pon_ or []):
            z_.writestr(n, x)
    if toca:
        with open(p, "rb") as f:
            crudo = f.read()
        with open(p, "wb") as f:
            f.write(toca(crudo))
    lanza(error, lambda: transfer.import_version(s, p, known, max_bytes=max_bytes), que, texto)
    restos = [f for d, _, fs in os.walk(os.path.join(s.root)) for f in fs
              if "accepted" not in d and f != "store.lock"]
    if restos:
        check(False, "%s: deja restos %s" % (que, restos))


W, C = "files/version/model.safetensors", "files/version/config.json"
otro = safetensors(a=[8] * 8)
for n in ("../fuera.json", "/etc/fuera.json", "files/version/../../x.json", "files\\x.json",
          "files/version/extra.json", "malo.py"):
    prueba("fichero de más: " + n, "should not be there", pon_=[(n, b"{}")])
prueba("peso cambiado", "checksum", cambia={W: otro})
prueba("tamaño distinto", "size", cambia={W: otro + b"0"})
prueba("falta un fichero", quita=[C])
prueba("zip más grande de lo admitido", "larger", max_bytes=50)


def nombra(viejo, nuevo):
    def cambia_(m):
        fs = m["version"]["files"]
        fs[nuevo] = fs.pop(viejo)
    return cambia_


prueba("ruta fuera, declarada en el manifiesto", "not allowed", quita=[C],
       pon_=[("files/version/../../x.json", b"{}")],
       manifiesto=nombra("config.json", "../../x.json"))
prueba("un pickle declarado", "not allowed", quita=[C], pon_=[("files/version/x.pkl", b"{}")],
       manifiesto=nombra("config.json", "x.pkl"))


def declara(nombre, contenido):
    def cambia_(m):
        m["version"]["files"][nombre] = {"sha256": sha(contenido), "size": len(contenido)}
    return cambia_


prueba("safetensors con basura dentro", cambia={W: b"\xff" * 64}, error=api.LocalizedError,
       manifiesto=declara("model.safetensors", b"\xff" * 64))
prueba("json con basura dentro", cambia={C: b"{no"}, manifiesto=declara("config.json", b"{no"))
prueba("bomba: el zip declara poco y trae mucho", cambia={C: b"0" * (30 << 20)},
       comprime=zipfile.ZIP_DEFLATED)
prueba("versión de esquema futura", "newer", manifiesto=lambda m: m["version"].update(schema=9))
prueba("número que no es número", manifiesto=lambda m: m["version"].update(number="1"))
prueba("base que no es la suya", manifiesto=lambda m: m["base"].update(id="otra"))
prueba("sin manifiesto", quita=["manifest.json"])
prueba("manifiesto que no es JSON", cambia={"manifest.json": b"\xff\xfe"})
prueba("zip cortado", toca=lambda x: x[:len(x) // 2])
prueba("no es un zip", toca=lambda x: b"hola")
prueba("bit cambiado dentro", toca=lambda x: x.replace(BUENO[W], BUENO[W][:-1] + b"\x01"))


def cambia_base(m):
    m["base"]["files"]["model.safetensors"] = {"sha256": sha(otro), "size": len(otro)}


prueba("pesos cambiados que dicen ser los del catálogo", "original",
       cambia={"files/base/model.safetensors": otro}, manifiesto=cambia_base)
s = api.Store(carpeta())
m = json.loads(BUENO["manifest.json"])
for parte in ("version", "base"):
    m[parte]["licence"] = copy.deepcopy(LIBRE)
    m[parte]["forbids"] = []
p = os.path.join(carpeta(), "libre.zip")
with zipfile.ZipFile(p, "w") as z:
    for n, x in dict(BUENO, **{"manifest.json": json.dumps(m)}).items():
        z.writestr(n, x)
lanza(api.LicenceError, lambda: transfer.import_version(s, p, conocido),
      "un modelo restringido no entra diciendo que es libre")
catalogo = api.Catalog()
for nombre in ("google/timesfm-3.0-pytorch", "GOOGLE/TIMESFM-3.0-PYTORCH"):
    m["base"]["origin"] = {"repo": nombre, "commit": "0" * 40}
    with zipfile.ZipFile(p, "w") as z:
        for n, x in dict(BUENO, **{"manifest.json": json.dumps(m)}).items():
            z.writestr(n, x)
    lanza(api.LicenceError, lambda: transfer.import_version(s, p, catalogo.of_origin),
          "ni escribiendo el nombre de otra forma: " + nombre)
    check(s.versions() == [], "no se guarda")
prueba("origen que no es un origen", manifiesto=lambda m: m["version"].update(origin="x"))
lanza(api.Cancelled, lambda: transfer.export_version(a, hija["id"], ruta + "2",
                                                     should_stop=lambda: True), "parar al exportar")
check(not [f for f in os.listdir(os.path.dirname(ruta)) if f != os.path.basename(ruta)],
      "sin restos")
fin()
