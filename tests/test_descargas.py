# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Catálogo, búsqueda y descargas, con un servidor falso."""
from _util import carpeta, check, fin, lanza

import hashlib
import os
from dataclasses import replace

from _falso import HuggingFace, Respuesta, Servidor, ficha, safetensors, sha
from orangecontrib.orange_gualbe_fund import api
from orangecontrib.orange_gualbe_fund.core import adapters, areas, http, sources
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
check(all(e.areas and "general" in e.areas for e in cat) and len(cat.get("tabpfn-3").areas) == 7,
      "y en qué áreas valen, todas revisadas")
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
for cabeceras, minutos in (({"RateLimit": '"api";r=0;t=104'}, 2), ({"Retry-After": "290"}, 5)):
    h, s = cliente(**{"/r": Respuesta(429, cabeceras=cabeceras)})
    lanza(api.TooMany, lambda: h.bytes(U + "/r"), "demasiadas peticiones: dice cuánto esperar",
          "try again in %d min" % minutos)
    check(len(s.pedidas) == 1, "y no insiste antes de tiempo")
h, s = cliente(**{"/r": Respuesta(429)})
lanza(api.TooMany, lambda: h.bytes(U + "/r"), "sin decir cuánto, tras reintentar", "Too many")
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
r = api.search(hf, "chronos & más", "time-series-forecasting").rows
check([m["repo"] for m in r] == ["b/chronos"] and r[0]["restricted"] and r[0]["adapter"] ==
      "chronos" and "chronos+%26+m%C3%A1s" in hf.session.pedidas[0][0], "buscar")


def nombres(r):
    return [m["repo"] for m in r.rows]


# lo más descargado no es de aquí: si no filtra el servidor, casi no queda nada
hf = HuggingFace([ficha("chat/%d" % i, "text-generation", 10 ** 6) for i in range(300)] + [
    ficha("%s/%d" % (t, i), t, 100 * i + n) for n, t in enumerate(api.PIPELINES) for i in range(5)] +
    [ficha("ambas/tabla", "tabular-regression", 9999, tags=list(api.PIPELINES[:2]))], pagina=2)
red = http.Http(hf)
a = api.search(red)
check(len(a.rows) == 12 and all("pipeline_tag=" in u for u, _ in hf.pedidas) and len(hf.pedidas) == 6 and not a.failures and set(a.more) == set(
    api.PIPELINES), "sin texto ni tarea: dos de cada una de las seis")
check(nombres(a)[0] == "ambas/tabla" and nombres(a).count("ambas/tabla") == 1 and
      [m["downloads"] for m in a.rows] == sorted((m["downloads"] for m in a.rows), reverse=True),
      "la que está en dos tareas sale una vez, y todas por descargas")
otra = sources.Found(a.rows, {k: sources._first_page("", k, 100, "pipeline_tag")
                              for k in api.PIPELINES[:2]})
check(nombres(api.search(red, after=otra)).count("ambas/tabla") == 1,
      "y si vuelve a llegar, no se repite")
del hf.pedidas[6:]
b = api.search(red, after=a)
check(len(hf.pedidas) == 12 and len(b.rows) == 24 and set(nombres(a)) < set(nombres(b)),
      "los siguientes se añaden: %d" % len(b.rows))
c = api.search(red, after=b)
check(len(c.rows) == 31 and not c.more and len(set(nombres(c))) == 31, "hasta que no hay más")
n = len(hf.pedidas)
check(api.search(red, after=c) is c and len(hf.pedidas) == n, "y entonces no se pide nada")
check(len(api.search(red, "tabular").rows) == 4 and all("search=tabular" in u for u, _ in
      hf.pedidas[n:]), "con palabras, en todas las tareas")
hf.fallan = {"image-classification": Respuesta(400)}
a = api.search(red)
check(len(a.rows) == 10 and list(a.failures) == ["image-classification"], "una tarea que falla")
hf.fallan = {}
b = api.search(red, after=a)
check("image-classification/4" in nombres(b) and not b.failures, "se vuelve a pedir con las demás")
hf.fallan = dict.fromkeys(api.PIPELINES, Respuesta(429, cabeceras={"RateLimit": '"api";r=0;t=61'}))
lanza(api.TooMany, lambda: api.search(red), "si fallan todas, un error", "2 min")
lanza(api.Cancelled, lambda: api.search(red, should_stop=lambda: True), "se puede parar")
hf.fallan = {}
malo = Todo({"x": [modelo]})
de_antes = malo.request
malo.request = lambda *a, **k: Respuesta(200, de_antes(*a, **k).cuerpo, {
    "Link": '<https://huggingface.co/otra/cosa?cursor=1>; rel="next"'})
check(not api.search(http.Http(malo), pipeline="time-series-forecasting").more,
      "una dirección de página que no es de la búsqueda no se sigue")

# -- tareas y áreas -----------------------------------------------------------------------------
T = api.PIPELINES
hf = HuggingFace([
    ficha("a/clases", T[0], 90), ficha("a/ambas", T[0], 80, tags=[T[0], T[1]]),
    ficha("a/valores", T[1], 70), ficha("a/preguntas", "question-answering", 99, tags=[T[1]]),
    ficha("a/frases", "sentence-similarity", 98, tags=[T[0]]),
    ficha("a/mezcla", T[1], 60, tags=[T[2], T[1]]),
    ficha("a/fotos", T[3], 50, "timm", tags=[T[3], T[5]])])
red = http.Http(hf)
r = api.search(red, pipeline=T[1])
check(nombres(r) == ["a/ambas", "a/valores", "a/mezcla"] and "filter=tabular-regression" in
      hf.pedidas[0][0], "una tarea: también los que la declaran sin ser la principal, y ningún ajeno")
r = {m["repo"]: m for m in api.search(red).rows}
check(len(r) == 5 and "a/preguntas" not in r, "ni al preguntar por todas")
check(r["a/clases"]["declared"] == (("table", ("classification",)),) and
      r["a/clases"]["tasks"] == ("classification",), "una tarea declarada")
check(r["a/ambas"]["declared"] == (("table", ("classification", "regression")),) and
      r["a/ambas"]["tasks"] == ("classification", "regression"), "dos")
check(r["a/mezcla"]["declared"] == (("table", ("regression",)), ("series", ("forecast",))) and
      r["a/mezcla"]["tasks"] == ("regression",), "de dos tipos de datos: primero la principal")
check(r["a/fotos"]["declared"] == (("image", ("classification", "zero-shot")),) and
      r["a/fotos"]["tasks"] == ("classification", "embedding"),
      "en imágenes, declararla no hace que el add-on sepa usarla")
hf = HuggingFace([ficha("c/%d" % i, "sentence-similarity", 100 - i, tags=[T[0]]) for i in range(2)] +
                 [ficha("a/uno", T[0], 5)], pagina=2)
r = api.search(http.Http(hf), pipeline=T[0])
check(not r.rows and list(r.more) == [T[0]] and nombres(api.search(http.Http(hf), after=r)) ==
      ["a/uno"], "una página toda de modelos ajenos: se puede seguir")

de = lambda *tags, repo="x/y": areas.areas_of(repo, tags)
check(de("Medical", "MRI", "vision") == {"health": "tags"}, "un área, con mayúsculas")
check(list(de("time_series", "Quantitative Finance", "biology")) == ["biology", "finance"],
      "varias, siempre en el mismo orden y con espacios o guiones")
check(de("foundation model") == {"general": "tags"} == de("time-series-foundation-models") and
      de("dataset:ILSVRC/imagenet-1k") == {"general": "data"}, "generalista")
check(de("foundation-model", "pathology") == {"health": "tags"},
      "un modelo fundacional de una sola cosa no es generalista")
check(de("finance", "dataset:Salesforce/GiftEvalPretrain") == {"general": "data", "finance": "tags"},
      "las dos, si los datos son variados")
check(de("observability", "foundation-models", repo="Datadog/Toto-9") == {
    "general": "family", "computing": "tags"}, "o si su familia está revisada")
check(de() == de("pytorch", "medicalish", "finance:x", "heart", "matter") == {},
      "nada, ni con etiquetas parecidas")
check(de(repo="medical/finance-general") == {}, "el nombre no se mira")
check(de("dinov2", repo="facebook/dinov2-base") == {"general": "family"} and
      de("dinov2", repo="microsoft/rad-dino") == {}, "la arquitectura no es la familia")
check(de("dinov2", "base_model:quantized:facebook/dinov2-small", repo="Xenova/d") == {
    "general": "family"} and de("dinov2", "base_model:finetune:facebook/dinov2-small",
                                repo="Xenova/d") == {}, "una conversión, sí; un ajuste, no")
check(de("dinov3", repo="facebook/dinov3-vitl16-pretrain-sat493m") == {"climate": "family"} and
      de("timm", "base_model:finetune:facebook/sapiens2-pretrain-1b", repo="timm/s") == {},
      "los revisados que no son generalistas")
check(areas.areas_of("a/b", [None, 3, "", "energy"]) == {"energy": "tags"}, "etiquetas raras")
index = [{"results": [{"dataset": {"name": "GIFT-Eval"}}, {"dataset": {"name": "GIFT-Eval"}},
                      {"dataset": {"name": None}}, {"dataset": "x"}, 7]}, "x", {"results": None}]
check(sources._reports(index) == ("GIFT-Eval",) and sources._reports("x") == () ==
      sources._reports(None) and len(sources._reports([{"results": [
          {"dataset": {"name": "d%d" % i}} for i in range(50)]}])) == sources.REPORTS,
      "con qué dicen haberlo medido")

catalogo = HuggingFace([ficha("google/timesfm-3.0-pytorch", "time-series-forecasting"),
                        ficha("Prior-Labs/" + cat.get("tabpfn-3").repo.split("/")[1],
                              "tabular-classification")])
catalogo.modelos += [
    ficha("a/grande", "tabular-regression", safetensors={"total": 5, "totalFileSize": 2 * 10 ** 9},
          siblings=[{"rfilename": "config.json"}, {"rfilename": "model.safetensors"}]),
    ficha("a/clip", "image-classification", biblioteca="timm",
          siblings=[{"rfilename": "open_clip_model.safetensors"}]),
    ficha("a/inseguro", "image-classification", biblioteca="timm", safetensors={"total": 5},
          siblings=[{"rfilename": "pytorch_model.bin"}, {"rfilename": "otra/m.safetensors"}]),
    ficha("jingang/TabICL", "tabular-classification",
          siblings=[{"rfilename": "tabicl-classifier-v2.ckpt"}])]
r = {m["repo"]: m for m in api.Models(carpeta(), http=http.Http(catalogo)).search().rows}
tfm3, pfn = r["google/timesfm-3.0-pytorch"], r[cat.get("tabpfn-3").repo]
check(tfm3["adapter"] == "timesfm3" and tfm3["restricted"] and pfn["adapter"] and
      pfn["access"] == api.LOGIN, "los del catálogo salen con lo que se sabe de ellos")
check(pfn["tasks"] == ("classification", "regression") and pfn["declared"] == () and
      list(pfn["areas"]) == list(cat.get("tabpfn-3").areas) and set(pfn["areas"].values()) ==
      {"reviewed"}, "sus tareas y sus áreas son las del catálogo, aunque declaren solo una")
m = api.Models(carpeta(), http=http.Http(catalogo))
n, claves = len(catalogo.pedidas), lambda *a: [e.key for e in m.also(*a)]
check(claves(T[1], []) == ["tabiclv2", "tabfm-1.1", "tabpfn-3.5-fast", "tabpfn-3"] and
      claves(T[1], [{"repo": "GOOGLE/tabfm-1.1.0-pytorch"}], "tab pfn") == [
          "tabpfn-3.5-fast", "tabpfn-3"] and claves(T[5], []) == ["siglip2-base"] and
      len(catalogo.pedidas) == n, "los revisados que hacen una tarea y no han salido, sin red")
check(tfm3["size"] == cat.get("timesfm-3").size and tfm3["safe"], "también su tamaño")
check(r["a/grande"]["size"] == 2 * 10 ** 9 and r["a/grande"]["safe"] is True, "tamaño de la lista")
check(r["a/clip"]["size"] is None and r["a/clip"]["safe"] is True, "sin tamaño, pero con pesos")
check(r["a/inseguro"]["size"] is None and r["a/inseguro"]["safe"] is False,
      "sin pesos en formato seguro, o en otra carpeta")
ckpt = r["jingang/TabICL"]
check(ckpt["adapter"] and ckpt["safe"], "los del catálogo que van en .ckpt se siguen pudiendo usar")
hf = http.Http(Todo({"x": modelo}))
e = sources.describe(hf, "b/chronos")
check(not e.reviewed and e.licence.restricted and [f.path for f in e.files] == [
    "config.json", "model.safetensors"], "ficha de un modelo sin revisar, sin su código")
lista = dict(modelo, pipeline_tag=T[0], tags=[T[0], T[1], "Finance", "license:mit"])
e = sources.describe(http.Http(Todo({"x": lista})), "b/chronos")
r = api.search(http.Http(Todo({"x": [lista]})), pipeline=T[0]).rows[0]
check((e.declared, e.tasks, e.areas) == (r["declared"], r["tasks"], tuple(r["areas"])) and
      e.works == (("table", ("classification", "regression")),) and e.areas == ("finance",),
      "la ficha dice lo mismo que la lista")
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
