# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Evaluaciones en el manifiesto, parentesco, comparar, volver atrás, borrar y limpiar."""
import json
import os
import subprocess
import sys
import time

from _falso import safetensors
from _modelos import informe
from _util import carpeta, check, fin, lanza

from orangecontrib.orange_gualbe_fund import api
from orangecontrib.orange_gualbe_fund.core import evaluations, files, lineage
from orangecontrib.orange_gualbe_fund.core.process import python_executable

LIBRE = {"id": "mit", "name": "MIT", "url": "", "restricted": False, "text_id": None, "subject": "a/b"}


def pon(s, nombre="Modelo", peso=1, version=None, **mas):
    ruta = os.path.join(carpeta(), "m")
    with open(ruta, "wb") as f:
        f.write(safetensors(a=[peso] * 8))
    return s.add(api.new_manifest(nombre, "tabicl", ["classification"], LIBRE, **mas),
                 {"model.safetensors": ruta}, version)


def evaluaciones():
    s = api.Store(carpeta())
    m = pon(s)
    m = s.add_metrics(m["id"], dict(informe(), imported=True))
    r = evaluations.read(m)[0]
    check(not r.imported and r.repeatable and r.id and r.date and r.reference == "CatBoost" and r.beats,
          "una evaluación medida aquí no se puede hacer pasar por importada, ni al revés")
    # lo guardado por la versión instalada del add-on: sin nada de lo nuevo
    vieja = s.add_metrics(pon(s)["id"], {"task": "forecast", "metrics": {"mae": 1.}, "reference":
                                         {"mae": 2.}, "beats_reference": True})
    r = evaluations.latest(vieja)
    check(r.reference_metrics == {"mae": 2.} and not r.repeatable and r.reference == "",
          "una evaluación antigua se lee, y se sabe que no se puede repetir")
    raras = [None, 3, "x", {}, {"metrics": 3}, {"metrics": {"a": float("nan")}},
             {"metrics": {"a": "1"}}, {"metrics": {"a": True}}, {"metrics": {"a": 1}, "reference": 7,
              "data": "x", "partitions": [], "difference": None, "task": 5, "date": {}}]
    leidas = evaluations.read(dict(m, metrics=raras))
    check(len(leidas) == 1 and leidas[0].task == "" and leidas[0].fingerprint == "",
          "lo que no se entiende no se enseña ni rompe nada")
    lee = lambda *a, **k: evaluations.read_one(informe(*a, **k))
    seguro = lambda auc=.9, **d: evaluations.read_one(informe(auc, difference=d)).sure
    check([seguro(p=.01), seguro(p=.2), seguro(p=None, low=None), seguro(low=.01), seguro(low=-.1),
           seguro(p="0"), seguro(p=True), seguro(.8, p=.01), seguro()] ==
          [True, False, False, True, False, False, False, False, False],
          "mejorar por poco no es mejorar con seguridad")
    igual = evaluations.comparable
    check([igual(lee(), lee(.8)), igual(lee(), lee(datos="c" * 64)), igual(lee(), lee(cortes="c" * 64)),
           igual(lee(), lee(task="regression")), igual(lee(), lee(datos="no")), igual(r, r)] ==
          ["same", "data", "cuts", "task", "unknown", "unknown"],
          "solo son comparables con los mismos datos y las mismas particiones")
    a, b, c = lee(.7), lee(.8), lee(.9, datos="c" * 64)
    juntas, por = evaluations.pairs([a, b, c], [lee(.6)])
    check(len(juntas) == 1 and juntas[0][0].metrics["auc"] == .8 and por is None,
          "de los mismos datos, la última de cada una")
    check(evaluations.pairs([c], [a]) == ([], "data") and evaluations.pairs([], [a]) == ([], None)
          and evaluations.pairs([c, lee(cortes="d" * 64)], [a]) == ([], "cuts"),
          "y si no se puede, por qué")


def atras():
    s = api.Store(carpeta())
    v = [pon(s, peso=i) for i in range(4)]
    for m in v:
        s.add_metrics(m["id"], informe())
    check(s.before(v[0]["id"]) is None, "sin nada activo no hay adónde volver")
    for m in v[:3]:
        s.set_state(m["id"], api.ACTIVE)
    estados = lambda: [s.get(m["id"])["state"] for m in v]
    check(s.before(v[2]["id"])["id"] == v[1]["id"], "antes de la tercera, la segunda")
    s.go_back(v[2]["id"])
    check(estados() == ["validated", "active", "validated", "draft"], "volver atrás")
    s.go_back(v[1]["id"])
    check(estados() == ["active", "validated", "validated", "draft"], "y otra vez: sigue hacia atrás")
    lanza(api.StoreError, lambda: s.go_back(v[0]["id"]), "desde la primera", "no earlier")
    s.set_state(v[2]["id"], api.ACTIVE)
    s.set_state(v[0]["id"], api.ARCHIVED)
    s.set_state(v[1]["id"], api.ACTIVE)
    s.set_state(v[2]["id"], api.ARCHIVED)
    check(s.before(v[1]["id"]) is None, "no se vuelve a una archivada")
    s.delete(v[2]["id"])
    check(s.before(v[1]["id"]) is None, "ni a una borrada")


def parentesco():
    s = api.Store(carpeta())
    base = pon(s, "Base", 1, "base-1", kind=api.BASE, state=api.ACTIVE)
    v1 = pon(s, "Mía", 2, base=base["id"], recipe={"mode": "lora", "opt": {"lr": .001}}, seed=1,
             data={"fingerprint": "a" * 64, "rows": 10}, libraries={"torch": "2.8"})
    v2 = pon(s, "Mía", 3, parent=v1["id"], base=base["id"], recipe={"mode": "lora",
             "opt": {"lr": .01}, "epochs": 3}, seed=1, data={"fingerprint": "a" * 64, "rows": 10},
             libraries={"torch": "2.9"})
    sola = pon(s, "Aparte", 4)
    todo = s.versions()
    r = lineage.tree(todo)
    check([n.manifest["name"] for n in r] == ["Aparte", "Base"]
          and [n.manifest["id"] for n in r[1].children] == [v1["id"]]
          and [n.manifest["id"] for n in r[1].children[0].children] == [v2["id"]],
          "una versión cuelga de la que sale; y la primera, de su base")
    sin = [m for m in todo if m["id"] != v1["id"]]
    r = lineage.tree(sin)
    check(r[1].children[0].manifest["id"] == v2["id"] and r[1].children[0].lost,
          "borrada la intermedia, cuelga de la base y se sabe que falta")
    giro = [dict(v1, parent=v2["id"], base=None), dict(v2, base=None)]
    check(sum(1 + len(n.children) for n in lineage.tree(giro)) == 2 and
          len(lineage.tree([dict(v1, parent=v1["id"], base=None)])) == 1,
          "un manifiesto que da vueltas no cuelga el programa")
    necesitan, salen = lineage.dependants(todo, base["id"])
    check([m["id"] for m in necesitan] == [v1["id"], v2["id"]] and not salen
          and [m["id"] for m in lineage.dependants(todo + [dict(sola, parent=v1["id"])],
                                                   v1["id"])[1]] == [v2["id"], sola["id"]],
          "qué depende de cada una")
    filas = {x.name: x for x in lineage.compare(v1, v2)}
    check(filas["opt.lr"].left == .001 and filas["opt.lr"].right == .01 and not filas["opt.lr"].same
          and filas["mode"].same and filas["epochs"].left is None and filas["Licence"].same
          and not filas["torch"].same and filas["rows"].same, "comparar: receta, datos, bibliotecas")
    grupos = [x.group for x in lineage.compare(v1, v2)]
    check(grupos == sorted(grupos, key=grupos.index), "por grupos")
    lanza(api.StoreError, lambda: s.delete(base["id"]), "borrar la base", "needs")


def espera_uso(raiz, version):
    uso = api.Store(raiz).lease(version)
    print("ya", flush=True)
    sys.stdin.readline()
    uso.release()


def borrar():
    s = api.Store(carpeta())
    a, b = pon(s, "A", 1), pon(s, "B", 1)
    pon(s, "C", 2)
    check(s.delete(a["id"], weights=True) == 0 and s.verify(b["id"]) == [],
          "lo compartido no se borra con uno")
    check(s.delete(b["id"], weights=True) == len(safetensors(a=[1] * 8))
          and s.leftovers() == {"weights": 0, "downloads": 0, "busy": 0},
          "con el último sí, y se dice cuánto libera")
    c = pon(s, "D", 5)
    p = subprocess.Popen([python_executable(), os.path.abspath(__file__), s.root, c["id"]],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    p.stdout.readline()
    quien = files.application()
    lanza(api.StoreError, lambda: s.delete(c["id"]), "en uso en otro programa",
          "in use now" + (" in " + quien if quien else ""))
    p.communicate(b"\n")
    check(s.why_kept(c["id"]) is None, "al cerrarse, ya se puede")

    # limpieza
    d = s.folder("downloads")
    for nombre, n in (("viejo.part", 100), ("viejo.lock", 0), ("entero", 50)):
        with open(os.path.join(d, nombre), "wb") as f:
            f.write(b"x" * n)
        os.utime(os.path.join(d, nombre), (time.time() - 600,) * 2)
    s.delete(c["id"])
    sobra = len(safetensors(a=[5] * 8))
    check(s.leftovers() == {"weights": sobra, "downloads": 150, "busy": 0}, "qué se puede limpiar")
    cerrojo = files.FileLock(os.path.join(d, "otro.lock"))
    with cerrojo.held():
        check(s.leftovers()["busy"] == 150 and s.clean(0, weights=False) == 0
              and os.path.exists(os.path.join(d, "entero")),
              "mientras alguien descarga no se toca nada de lo bajado")
    with open(os.path.join(d, "nuevo.part"), "wb") as f:
        f.write(b"x" * 7)
    check(s.leftovers()["busy"] == 7, "ni lo que se acaba de escribir")
    check(s.clean(None) == sobra and s.leftovers()["downloads"] == 150, "solo los pesos")
    check(s.clean(0, weights=False) == 150 and os.listdir(d) != [], "solo las descargas")
    malo = os.path.join(s.root, "versions", "futuro.json")
    with open(malo, "w", encoding="utf-8") as f:
        json.dump(dict(c, id="futuro", schema=99), f)
    e = pon(s, "E", 6)
    check(s.delete(e["id"], weights=True) == 0 and s.leftovers()["weights"] is None,
          "con un manifiesto que no se entiende no se borra ningún peso")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        espera_uso(*sys.argv[1:])
    else:
        evaluaciones()
        atras()
        parentesco()
        borrar()
        fin()
