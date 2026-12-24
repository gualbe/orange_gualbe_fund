# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""El inicio de sesión que piden los autores de TabPFN, con su web y su biblioteca de mentira."""
from _util import carpeta, check, fin, lanza

import http.server
import json
import os
import threading
import time
import types
import urllib.request
from dataclasses import replace

from _falso import TABPFN, safetensors, sha, sitio
from orangecontrib.orange_gualbe_fund import api
from orangecontrib.orange_gualbe_fund.core import sources
from orangecontrib.orange_gualbe_fund.core.catalog import RemoteFile

PESOS = safetensors(a=[1, 2, 3])
usuario = {"hace": "acepta"}
pedidas = []


class Web(http.server.BaseHTTPRequestHandler):
    """La web de los autores, con un usuario que acepta, que no acepta o que no hace nada."""

    def do_GET(self):
        pedidas.append(self.path)
        self.send_response(200)
        self.end_headers()
        if self.path.startswith("/w/"):
            self.wfile.write(PESOS)
        elif usuario["hace"] != "nada":
            vuelta = self.path.split("callback=")[1] + "/?token=" + (
                "buena" if usuario["hace"] == "acepta" else "mala")
            threading.Timer(.2, lambda: urllib.request.urlopen(vuelta).read()).start()

    def log_message(self, *a):
        pass


web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Web)
threading.Thread(target=web.serve_forever, daemon=True).start()
rutas = sitio(carpeta())
for n, texto in dict(TABPFN, **{"tabpfn/site.json": json.dumps(
        {"url": "http://127.0.0.1:%d" % web.server_address[1]})}).items():
    os.makedirs(os.path.dirname(os.path.join(rutas, n)), exist_ok=True)
    with open(os.path.join(rutas, n), "w", encoding="utf-8") as f:
        f.write(texto)
casa = os.environ["HOME"] = carpeta()                # la biblioteca guarda la sesión en casa

m = api.Models(carpeta())
entrada = replace(m.catalog.get("tabpfn-3.5-fast"), files=(
    RemoteFile("tabpfn-v3.5-fast-20260909.safetensors", len(PESOS), sha(PESOS)),))
motor = types.SimpleNamespace(root=m.store.root, status=lambda parte: estado[0])
estado, etapas = [api.MISSING], []


def entra(e=entrada, parar=None):
    with api.Client(m.engine, paths=[rutas], network=True) as c:
        return sources.sign_in(m.store, e, motor, c, None,
                               lambda etapa, hecho, total: etapas.append(etapa), parar)


lanza(api.LicenceError, entra, "antes hay que aceptar las condiciones en el add-on")
m.store.accept(entrada.licence_record())
lanza(api.EngineError, entra, "y tener la parte del motor que usa", "one more part")
check(not pedidas, "hasta ahí, sin abrir el navegador")
estado[0] = api.READY
lanza(api.LoginRequired, lambda: m.download(entrada), "por la vía normal no se descarga")

usuario["hace"] = "nada"
t, parar = time.monotonic(), threading.Event()
threading.Timer(1.5, parar.set).start()
lanza(api.Cancelled, lambda: entra(parar=parar.is_set), "se puede parar mientras espera")
check(time.monotonic() - t < 5 and etapas and etapas[0].startswith("Waiting"),
      "sin quedarse colgado, y diciendo a qué espera")
usuario["hace"] = "no acepta"
lanza(api.WorkerError, entra, "si no acepta la licencia, se dice", "not been accepted")
check(not m.store.versions() and not os.path.exists(os.path.join(casa, ".cache")),
      "y no queda nada guardado")

usuario["hace"] = "acepta"
lanza(api.SourceError, lambda: entra(replace(entrada, files=(
    replace(entrada.files[0], digest="0" * 64),))), "pesos que no son los revisados", "changed")
check(not m.store.versions(), "no se guardan")
v = entra()
check(v["id"] == entrada.version_id and v["licence"]["restricted"]
      and m.store.verify(v["id"]) == [], "con la sesión iniciada, el modelo queda guardado")
en_casa = [os.path.join(d, f) for d, _, fs in os.walk(casa) for f in fs]
check(en_casa == [os.path.join(casa, ".cache", "tabpfn", "auth_token")],
      "la credencial la guarda la biblioteca de sus autores, donde ella quiere")
nuestro = b"".join(open(os.path.join(d, f), "rb").read()
                   for d, _, fs in os.walk(m.store.root) for f in fs)
check(b"buena" not in nuestro, "y no aparece en nada que guarde el add-on")
antes = len(pedidas)
check(entra()["id"] == v["id"] and len(pedidas) == antes, "pedirlo otra vez no hace nada")
m.close()
web.shutdown()
fin()
