# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Almacén: contenido sin repetir, versiones, estados, herencia, limpieza y dos procesos a la vez."""
from _util import carpeta, check, fin, lanza

import json
import os
import subprocess
import sys

from _falso import safetensors, sha
from orangecontrib.orange_gualbe_fund import api
from orangecontrib.orange_gualbe_fund.core import files
from orangecontrib.orange_gualbe_fund.core.process import python_executable

LIBRE = {"id": "mit", "name": "MIT", "url": "", "restricted": False, "text_id": None,
         "subject": "a/libre"}
NC = dict(LIBRE, id="nc", name="NC", restricted=True, text_id="t1", subject="a/nc")
INFORME = {"task": "forecast", "metrics": {"mae": 1.0}, "reference": {"mae": 2.0},
           "beats_reference": True}


def pon(s, nombre="Modelo", pesos=1.0, licencia=LIBRE, version=None, **mas):
    """Guarda una versión de un fichero de pesos y otro de configuración."""
    d = carpeta()
    rutas = {}
    for n, b in (("model.safetensors", safetensors(a=[pesos] * 8)), ("config.json", b"{}")):
        rutas[n] = os.path.join(d, n)
        with open(rutas[n], "wb") as f:
            f.write(b)
    return s.add(api.new_manifest(nombre, "chronos", ["forecast"], licencia, **mas), rutas, version)


def escritor(raiz, quien, n):
    """Lo que hace cada proceso de la prueba de concurrencia."""
    s = api.Store(raiz)
    for i in range(n):
        m = pon(s, "Compartido", pesos=i % 3)
        s.annotate(m["id"], "%s-%d" % (quien, i))
        s.add_metrics(m["id"], INFORME)


def concurrencia():
    raiz, n, procesos = carpeta(), 12, 4
    lanzados = [subprocess.Popen([python_executable(), os.path.abspath(__file__), raiz, str(p),
                                  str(n)], stdout=subprocess.PIPE) for p in range(procesos)]
    for p in lanzados:
        p.communicate()
    s = api.Store(raiz)
    good, bad = s.scan()
    check(all(p.returncode == 0 for p in lanzados) and not bad, "los cuatro procesos terminan bien")
    check(sorted(m["number"] for m in good) == list(range(1, n * procesos + 1)),
          "%d versiones de 4 procesos a la vez, sin perder ni repetir ninguna" % len(good))
    check({m["notes"] for m in good} == {"%d-%d" % (p, i) for p in range(procesos)
                                         for i in range(n)}
          and all(len(m["metrics"]) == 1 for m in good), "ni una nota ni una métrica perdidas")
    check(len(list(s._objects())) == 4, "los pesos iguales se guardan una vez")


def main():
    check(files.carpeta_real().endswith("orange_gualbe_fund") and
          api.Store().root != files.carpeta_real(), "los tests no usan el almacén del usuario")
    s = api.Store(carpeta())
    m = pon(s)
    check(m["number"] == 1 and m["state"] == api.DRAFT and s.get(m["id"]) == m, "guardar y leer")
    m2 = pon(s)
    check(m2["number"] == 2 and m2["id"] != m["id"] and len(list(s._objects())) == 2,
          "misma cosa dos veces: otra versión, el mismo contenido")
    u = s.usage()[m["id"]]
    check(u["own"] == 0 and u["total"] > 0, "lo compartido no cuenta como propio")
    s.delete(m2["id"])
    check(pon(s)["number"] == 3, "un número borrado no se reutiliza")

    lanza(api.StoreError, lambda: s.set_state(m["id"], api.ACTIVE), "activar sin validar",
          "Validate")
    lanza(api.StoreError, lambda: s.add_metrics(m["id"], {"metrics": {"mae": 1}}),
          "métrica sin referencia", "reference")
    s.add_metrics(m["id"], INFORME)
    s.set_state(m["id"], api.VALIDATED)
    s.set_state(m["id"], api.ACTIVE)
    otra = pon(s, pesos=2)
    s.add_metrics(otra["id"], INFORME)
    s.set_state(otra["id"], api.ACTIVE)
    check((s.get(m["id"])["state"], s.get(otra["id"])["state"]) == (api.VALIDATED, api.ACTIVE),
          "solo una versión activa por modelo")
    lanza(api.StoreError, lambda: s.delete(otra["id"]), "borrar la activa", "active")

    # herencia y modelo base
    base = pon(s, "Restringido", 5, NC, "a-nc-1", kind=api.BASE, state=api.ACTIVE,
               forbids=["distribution"])
    hija = pon(s, "Ajustada", 6, LIBRE, base=base["id"])
    nieta = pon(s, "Ajustada", 7, LIBRE, parent=hija["id"])
    check(nieta["licence"] == NC and nieta["forbids"] == ["distribution"],
          "la licencia restringida llega hasta la nieta")
    check(pon(s, "Restringido", 5, NC, "a-nc-1", kind=api.BASE, state=api.ACTIVE) == base,
          "el mismo modelo descargado dos veces es uno")
    e = s.spec(hija["id"])
    check(set(e["files"]) == set(e["delta"]) == {"model.safetensors", "config.json"}
          and e["files"]["model.safetensors"] != e["delta"]["model.safetensors"],
          "una versión ajustada se carga con su base")
    lanza(api.StoreError, lambda: s.delete(base["id"]), "borrar una base en uso", "needs")
    lanza(api.StoreError, lambda: s.set_state(base["id"], api.DRAFT), "una base no es borrador")

    # condiciones
    check(s.is_accepted(LIBRE) and not s.is_accepted(NC), "lo restringido hay que aceptarlo")
    lanza(api.LicenceError, lambda: s.require_accepted(NC), "sin aceptar", "a/nc")
    s.accept(NC)
    check(s.is_accepted(NC) and not s.is_accepted(dict(NC, text_id="t2"))
          and not s.is_accepted(dict(NC, subject="a/otro")),
          "se acepta ese texto y ese modelo, no otros")

    # daño, limpieza y uso
    ruta = s.object_path(otra["files"]["model.safetensors"]["sha256"])
    os.chmod(ruta, 0o644)
    with open(ruta, "r+b") as f:
        f.write(b"x")
    check(s.verify(otra["id"]) == ["model.safetensors"] and s.verify(m["id"]) == [],
          "un peso cambiado se detecta")
    lanza(api.StoreError, lambda: s.spec(otra["id"]), "y no se puede usar", "missing")
    bueno = os.path.join(carpeta(), "x")
    with open(bueno, "wb") as f:
        f.write(safetensors(a=[2] * 8))
    s.restore(otra["id"], "model.safetensors", bueno)
    check(s.verify(otra["id"]) == [], "y se repone")
    sobra = pon(s, "Sobra", 9)
    uso = s.lease(sobra["id"])
    lanza(api.StoreError, lambda: s.delete(sobra["id"]), "borrar algo en uso", "in use")
    uso.release()
    s.delete(sobra["id"])
    antes = {m_["id"] for m_ in s.versions()}
    libre = s.clean()
    check(libre == len(safetensors(a=[9] * 8)) and {m_["id"] for m_ in s.versions()} == antes
          and all(s.verify(v) == [] for v in antes), "limpiar quita solo lo que nadie usa")
    malo = os.path.join(s.root, "versions", "futuro.json")
    with open(malo, "w", encoding="utf-8") as f:
        json.dump(dict(m, schema=99), f)
    check(len(s.versions()) == len(antes) and "futuro" in s.scan()[1],
          "una versión que no se entiende no esconde las demás")
    lanza(api.StoreError, s.clean, "y entonces no se limpia nada", "futuro")
    os.remove(malo)

    # nombres peligrosos y ficheros que no deben entrar
    for n in ("../x.json", "/x.json", "a/../b.json", "x.pkl", "x.py", ".x.json", "a\\b.json", "x"):
        lanza(api.StoreError, lambda n=n: s.add(api.new_manifest("x", "chronos", ["forecast"],
                                                                LIBRE), {n: bueno}), "fichero " + n)
    lanza(api.StoreError, lambda: s.get("../store"), "identificador con ruta")
    check(sha(b"x") != files.fingerprint([1.0, 2.0]) == files.fingerprint([1.0, 2.0])
          != files.fingerprint([1.0, 3.0]), "huella de datos")
    concurrencia()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        escritor(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    else:
        main()
        fin()
