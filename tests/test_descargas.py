# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Catálogo, búsqueda y descargas, con un servidor falso."""
from _util import carpeta, check, fin, lanza

import hashlib
import os
from dataclasses import replace

from _falso import Respuesta, Servidor, safetensors, sha
from orangecontrib.orange_gualbe_fund import api
from orangecontrib.orange_gualbe_fund.core import adapters, http, sources
from orangecontrib.orange_gualbe_fund.core.catalog import Entry, Licence, RemoteFile

# -- catálogo real ------------------------------------------------------------------------
cat = api.Catalog()
check(len(cat) == 20 and {e.data for e in cat} == {"table", "series", "image"},
      "20 modelos de los tres tipos")
check({e.key for e in cat if e.licence.restricted} == {
    "timesfm-3", "tabfm-1.1", "tabpfn-3.5-fast", "tabpfn-3", "dinov3-vit-small",
    "convnextv2-nano"}, "los de uso restringido")
check(all(e.licence.text_id and e.licence.summary and e.licence.url.startswith("https://")
          for e in cat if e.licence.restricted), "con enlace, resumen y texto que se acepta")
check(all(e.adapter in adapters.names() and adapters.get(e.adapter).data == e.data for e in cat),
      "todos tienen adaptador de su tipo de datos")
check(all(e.trained_on for e in cat), "y dicen con qué se entrenaron")
check(all(http.allowed(e.url(f)) for e in cat for f in e.files), "en servidores permitidos")
check(cat.of_origin(cat.get("tabfm-1.1").origin()) is cat.get("tabfm-1.1") and cat.of_origin(
    dict(cat.get("tabfm-1.1").origin(), commit="0" * 40)).licence.restricted,
      "otro commit de un modelo restringido sigue siendo restringido")

# -- servidores ---------------------------------------------------------------------------
for url, vale in (("https://huggingface.co/a", True), ("https://us.aws.cdn.hf.co/a", True),
                  ("http://huggingface.co/a", False), ("https://huggingface.co.malo.com/a", False),
                  ("https://malohf.co/a", False), ("https://x@huggingface.co/a", False),
                  ("https://huggingface.co:8443/a", False), ("file:///etc/passwd", False)):
    check(http.allowed(url) == vale, "%s %s" % ("permitido" if vale else "prohibido", url))
http.TIMEOUT = (.1, .1)
http._sleep = lambda s, parar: None
U = "https://huggingface.co/x"


def cliente(**contenido):
    s = Servidor({U + k if k.startswith("/") else k: v for k, v in contenido.items()})
    return http.Http(s), s


h, s = cliente(**{"/r": Respuesta(302, cabeceras={"Location": "https://malo.com/y"})})
lanza(api.SourceError, lambda: h.bytes(U + "/r"), "no sigue a un servidor desconocido", "malo.com")
check(len(s.pedidas) == 1, "ni llega a pedirle nada")
h, s = cliente(**{"/r": Respuesta(302, cabeceras={"Location": "/x/fin"}), "/fin": b"ya"})
check(h.bytes(U + "/r")[0] == b"ya", "sigue las redirecciones buenas")
h, s = cliente(**{"/r": Respuesta(302, cabeceras={"Location": "/x/r"})})
lanza(api.SourceError, lambda: h.bytes(U + "/r"), "bucle de redirecciones", "redirects")
h, s = cliente(**{"/r": [Respuesta(503), Respuesta(429, cabeceras={"Retry-After": "1"}), b"ok"]})
check(h.bytes(U + "/r")[0] == b"ok", "reintenta si el servidor está saturado")
h, s = cliente(**{"/r": b"x" * 100})
lanza(api.SourceError, lambda: h.bytes(U + "/r", 50), "respuesta demasiado grande", "larger")
h, s = cliente(**{"/r": Respuesta(401)})
lanza(api.SourceError, lambda: h.bytes(U + "/r"), "pide cuenta: no insiste", "account")
check(len(s.pedidas) == 1, "una sola petición")
h, s = cliente()
lanza(api.SourceError, lambda: h.json(U + "/nada"), "no existe", "404")

# -- descargar un fichero -------------------------------------------------------------------
GRANDE = os.urandom(3 << 20)
H = sha(GRANDE)
d = carpeta()
ruta = os.path.join(d, "g")
h, s = cliente(**{"/g": [Respuesta(200, GRANDE, corta=1 << 20), GRANDE]})
visto = []
h.download(U + "/g", ruta, len(GRANDE), H, visto.append)
with open(ruta, "rb") as f:
    check(f.read() == GRANDE and s.pedidas[1][1].get("Range") == "bytes=%d-" % (1 << 20),
          "una conexión cortada se sigue por donde iba")
check(visto == sorted(visto) and visto[-1] == len(GRANDE), "el progreso avanza hasta el final")
ruta = os.path.join(d, "g2")
hecho = [0]
lanza(api.Cancelled, lambda: h.download(U + "/g", ruta, len(GRANDE), H,
                                        lambda n: hecho.__setitem__(0, n),
                                        lambda: hecho[0] > 1 << 20), "parar a mitad")
check(os.path.exists(ruta + ".part") and not os.path.exists(ruta), "queda a medias, y se nota")
s.pedidas.clear()
h.download(U + "/g", ruta, len(GRANDE), H)
check("Range" in s.pedidas[0][1] and os.path.exists(ruta), "otro día sigue por donde iba")
ruta = os.path.join(d, "g3")
with open(ruta + ".part", "wb") as f:
    f.write(b"basura de otra cosa")
h.download(U + "/g", ruta, len(GRANDE), H)
check(os.path.exists(ruta), "un trozo malo se descarta y se empieza de cero")
ruta = os.path.join(d, "g4")
lanza(api.SourceError, lambda: h.download(U + "/g", ruta, len(GRANDE), sha(b"otro")),
      "huella que no coincide", "checksum")
check(not os.path.exists(ruta) and not os.path.exists(ruta + ".part"), "no queda nada")
lanza(api.SourceError, lambda: h.download(U + "/g", ruta, 1000, H), "más grande de lo declarado",
      "declared")
git = "git:" + hashlib.sha1(b"blob 5\0hola\n").hexdigest()
h, s = cliente(**{"/c": b"hola\n"})
h.download(U + "/c", os.path.join(d, "c"), 5, git)
check(os.path.exists(os.path.join(d, "c")), "huella de git en los ficheros pequeños")

# -- descargar un modelo ----------------------------------------------------------------------
PESOS, CONF = safetensors(bloque__0__w=[[1., 2.], [3., 4.]], bloque__1__w=[1., 2.]), b"{}\n"
lib = Licence("mit", "MIT", "", False)
E = Entry("falso", "Falso", "F", "series", ("forecast",), "a/falso", "a" * 40, (
    RemoteFile("config.json", len(CONF),
               "git:" + hashlib.sha1(b"blob %d\0" % len(CONF) + CONF).hexdigest()),
    RemoteFile("model.safetensors", len(PESOS), sha(PESOS))), lib, "chronos")
servidor = Servidor({E.url(E.files[0]): CONF, E.url(E.files[1]): PESOS})
red = http.Http(servidor)
a = sources.anatomy(red, E)["model.safetensors"]
check(a.parameters == 6 and a.dtypes == {"F32": 6} and len(a.blocks()) >= 1
      and all("Range" in p[1] for p in servidor.pedidas), "por dentro, sin descargarlo")
st = api.Store(carpeta())
check(api.missing(st, E) == (E.size, 0), "cuánto falta")
v = sources.download(st, E, red)
check(v["id"] == E.version_id and v["kind"] == api.BASE and v["origin"]["commit"] == "a" * 40
      and st.verify(v["id"]) == [] and not [
          n for n in os.listdir(os.path.join(st.root, "downloads")) if not n.endswith(".lock")],
      "modelo guardado, sin restos")
servidor.pedidas.clear()
sources.download(st, E, red)
check(not servidor.pedidas and api.missing(st, E) == (0, E.size), "la segunda vez no usa la red")
os.remove(st.object_path(v["files"]["model.safetensors"]["sha256"]))
sources.download(st, E, red)
check(st.verify(v["id"]) == [] and len(servidor.pedidas) == 1, "repone solo lo que falta")
NC = replace(E, key="nc", repo="a/nc", licence=Licence("nc", "NC", "https://x", True, "t1"))
servidor.contenido.update({NC.url(f): x for f, x in zip(NC.files, (CONF, PESOS))})
servidor.pedidas.clear()
lanza(api.LicenceError, lambda: sources.download(st, NC, red), "restringido sin aceptar")
check(not servidor.pedidas, "no pide ni un byte")
st.accept(NC.licence_record())
check(sources.download(st, NC, red)["licence"]["restricted"], "aceptado, se descarga")
tabpfn = cat.get("tabpfn-3")
st.accept(tabpfn.licence_record())
servidor.pedidas.clear()
lanza(api.LoginRequired, lambda: sources.download(st, tabpfn, red), "TabPFN, con sus autores")
check(not servidor.pedidas, "sin buscar otro camino")
lanza(api.SourceError, lambda: sources.download(st, cat.get("tabiclv2"), red),
      "un .ckpt necesita el motor", "engine")

# -- búsqueda en vivo ---------------------------------------------------------------------------
modelo = {"id": "b/chronos", "pipeline_tag": "time-series-forecasting", "downloads": 5,
          "library_name": "chronos-forecasting", "tags": ["license:cc-by-nc-4.0"], "sha": "b" * 40,
          "lastModified": "2026-01-02T00:00:00.000Z", "gated": False,
          "cardData": {"license": "cc-by-nc-4.0"}, "siblings": [
              {"rfilename": "config.json", "size": 3, "blobId": "1" * 40},
              {"rfilename": "model.py", "size": 3, "blobId": "2" * 40},
              {"rfilename": "model.safetensors", "size": 9, "blobId": "3" * 40,
               "lfs": {"sha256": "4" * 64}}]}


class Todo(Servidor):
    def request(self, method, url, headers=None, **kw):
        self.pedidas.append((url, {}))
        import json
        return Respuesta(200, json.dumps(self.contenido["x"]).encode())


raro = dict(modelo, id="c/chat", pipeline_tag="text-generation")
hf = http.Http(Todo({"x": [modelo, raro]}))
r = api.search(hf, "chronos & más", "time-series-forecasting")
check([m["repo"] for m in r] == ["b/chronos"] and r[0]["restricted"] and r[0]["adapter"] ==
      "chronos" and "chronos+%26+m%C3%A1s" in hf.session.pedidas[0][0], "buscar")
hf = http.Http(Todo({"x": modelo}))
e = sources.describe(hf, "b/chronos")
check(not e.reviewed and e.licence.restricted and [f.path for f in e.files] == [
    "config.json", "model.safetensors"], "ficha de un modelo sin revisar, sin su código")
lanza(api.SourceError, lambda: sources.describe(hf, "../../x"), "nombre raro", "name")
cambiado = dict(modelo, id="Prior-Labs/tabpfn_3", pipeline_tag="tabular-classification",
                cardData={"license": "apache-2.0"}, tags=[], library_name="tabpfn")
e = api.Models(carpeta(), http=http.Http(Todo({"x": cambiado}))).describe("Prior-Labs/tabpfn_3")
check(e.licence.restricted and e.access == "login" and "distillation" in e.forbids,
      "un modelo del catálogo que ha cambiado conserva sus condiciones y su vía de acceso")
# Hugging Face no distingue mayúsculas en los nombres
tfm = cat.get("timesfm-3")
for nombre in (tfm.repo.upper(), " " + tfm.repo.title()):
    for cambio in ({}, {"commit": "0" * 40}, {"key": "otra"}):
        e = cat.of_origin(dict(tfm.origin(), repo=nombre, **cambio))
        check(e is not None and e.licence.restricted and e.forbids == ("distribution",),
              "%r %s sigue siendo restringido" % (nombre, cambio))
for commit in ("b" * 40, tfm.commit):
    e = api.Models(carpeta(), http=http.Http(Todo({"x": dict(
        modelo, id=tfm.repo.upper(), sha=commit, cardData={"license": "mit"})}))).describe(
            tfm.repo.upper())
    check(e.licence.restricted and e.forbids == ("distribution",)
          and e.reviewed == (commit == tfm.commit), "y su ficha en vivo, con sus condiciones")
e = sources.describe(http.Http(Todo({"x": modelo})), "B/CHRONOS")
check(e.repo == e.key == "b/chronos", "la ficha lleva el nombre que da el servidor")
hf = http.Http(Todo({"x": dict(modelo, siblings=[
    {"rfilename": "model.bin", "size": 3, "blobId": "1" * 40}])}))
lanza(api.SourceError, lambda: sources.describe(hf, "b/chronos"), "solo pesos inseguros", "safe")
hf = http.Http(Todo({"x": {"error": 1}}))
lanza(api.SourceError, lambda: api.search(hf), "respuesta rara")
fin()
