# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Motor, modelos y servidor de mentira: los tests ni usan la red ni instalan PyTorch.

El proceso motor es el de verdad; lo falso son las bibliotecas que carga. La de Chronos hace lo
que diga el ``config.json`` del modelo: responder, tardar, escribir por la salida o morirse.
"""
import hashlib
import io
import json
import os
import re
import struct
import zipfile
from urllib.parse import parse_qs, urlsplit

import numpy as np

_NUMPY = os.path.dirname(os.path.dirname(os.path.abspath(np.__file__)))
_VACIOS = ("torchvision", "transformers", "safetensors", "tabicl", "timm", "peft", "timesfm3",
           "timesfm3/torch", "tabfm", "xgboost")
_PAQUETES = ("torch", "torchvision", "transformers", "safetensors", "tabicl",
             "chronos-forecasting", "timm", "peft", "timesfm", "tabfm", "xgboost", "numpy",
             "scikit-learn")
CODIGO = {
    # el numpy de Orange, y solo él
    "numpy/__init__.py": "import sys\nsys.path.insert(0, %r)\ndel sys.modules['numpy']\n"
                         "import numpy\nsys.path.remove(%r)\n" % (_NUMPY, _NUMPY),
    "torch/__init__.py": """
import numpy as np
from . import nn
def arange(n, device=None): return np.arange(n)
class _No:
    @staticmethod
    def is_available(): return False
cuda = _No
class backends: mps = _No
""",
    "torch/nn.py": """
class Layer:
    def __init__(self): self.hooks = []
    def register_forward_pre_hook(self, f):
        self.hooks.append(f); hooks = self.hooks
        class Hook:
            def remove(self): hooks.remove(f)
        return Hook()
    def __call__(self):
        for h in list(self.hooks): h(self, ())
class ModuleList(list): pass
class Net:
    def __init__(self): self.layers = ModuleList([Layer()])
    def modules(self): return [self, self.layers]
""",
    "chronos/__init__.py": """
import json, os, sys, time
import numpy as np
from torch import nn
class BaseChronosPipeline:
    quantiles = [.1, .5, .9]
    @classmethod
    def from_pretrained(cls, folder, device_map=None, local_files_only=None):
        self = cls(); self.model = nn.Net()
        with open(os.path.join(folder, "config.json")) as f: self.config = json.load(f)
        assert os.path.exists(os.path.join(folder, "model.safetensors"))
        return self
    def predict_quantiles(self, inputs, prediction_length, quantile_levels, **kw):
        c = self.config
        print("ruido por la salida"); sys.stdout.flush(); os.write(1, b"mas ruido\\n")
        if c.get("socket"):
            import socket; socket.create_connection(("example.com", 443), 2)
        if c.get("muere"): os._exit(7)
        if c.get("falla"): raise ValueError(c["falla"])
        end = time.monotonic() + c.get("tarda", 0)
        while time.monotonic() < end:
            time.sleep(.01)
            if not c.get("sordo"): self.model.layers[0]()
        q, m = [], []
        cross = kw.get("cross_learning", True)            # como la de Chronos-3
        mezcla = sum(float(np.nanmean(y["target"] if isinstance(y, dict) else y))
                     for y in inputs) if cross else 0
        for y in inputs:
            y = y["target"] if isinstance(y, dict) else y
            last = np.nan_to_num(y[:, -1:]) + c.get("suma", 0) + mezcla
            if c.get("nan"): last = last * np.nan
            m.append(np.repeat(last, prediction_length, 1))
            q.append(m[-1][:, :, None] + np.array(quantile_levels) - .5)
        return q, m
"""}


def ficheros_motor():
    """``{ruta: contenido}`` de los paquetes falsos."""
    out = {n + "/__init__.py": "" for n in _VACIOS}
    out.update(CODIGO)
    for p in _PAQUETES:
        out["%s-1.0.dist-info/METADATA" % p.replace("-", "_")] = \
            "Metadata-Version: 2.1\nName: %s\nVersion: 1.0\n" % p
    return out


def sitio(ruta):
    """Carpeta de paquetes falsos, ya desempaquetada."""
    for n, texto in ficheros_motor().items():
        p = os.path.join(ruta, n)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(texto)
    return ruta


def rueda(ficheros):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for n, texto in ficheros.items():
            z.writestr(n, texto)
    return out.getvalue()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def safetensors(**tensores):
    """Un fichero safetensors con matrices float32."""
    cabecera, datos = {}, b""
    for n, a in tensores.items():
        b = np.asarray(a, dtype="<f4").tobytes()
        cabecera[n.replace("__", ".")] = {"dtype": "F32", "shape": list(np.shape(a)),
                                          "data_offsets": [len(datos), len(datos) + len(b)]}
        datos += b
    h = json.dumps(cabecera).encode()
    return struct.pack("<Q", len(h)) + h + datos


class Respuesta:
    def __init__(self, codigo, cuerpo=b"", cabeceras=None, corta=None):
        self.status_code, self.cuerpo, self.headers = codigo, cuerpo, cabeceras or {}
        self.corta = corta

    def iter_content(self, n):
        import requests
        cuerpo = self.cuerpo if self.corta is None else self.cuerpo[:self.corta]
        for i in range(0, len(cuerpo), n):
            yield cuerpo[i:i + n]
        if self.corta is not None:
            raise requests.ConnectionError("cortada")

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def ficha(repo, tarea, descargas=1, biblioteca=None, **mas):
    """Un modelo como lo da la lista de Hugging Face."""
    return dict({"id": repo, "pipeline_tag": tarea, "downloads": descargas, "gated": False,
                 "library_name": biblioteca, "tags": [tarea, "license:mit"], "private": False,
                 "lastModified": "2026-01-02T00:00:00.000Z"}, **mas)


class Servidor:
    """Sesión de requests falsa: ``{url: bytes | Respuesta | lista (una por petición)}``."""

    def __init__(self, contenido):
        self.contenido, self.pedidas = dict(contenido), []

    def request(self, method, url, headers=None, **kw):
        self.pedidas.append((url, dict(headers or {})))
        assert method == "GET" and kw["allow_redirects"] is False
        r = self.contenido.get(url, Respuesta(404))
        if isinstance(r, list):
            r = r.pop(0) if len(r) > 1 else r[0]
        if isinstance(r, Exception):
            raise r
        if isinstance(r, Respuesta) and r.corta is None:
            return r
        corta, r = (r.corta, r.cuerpo) if isinstance(r, Respuesta) else (None, r)
        rango = re.match(r"bytes=(\d+)-(\d*)", (headers or {}).get("Range", ""))
        if rango:
            a, b = int(rango[1]), int(rango[2]) + 1 if rango[2] else len(r)
            return Respuesta(206, r[a:b], corta=corta)
        return Respuesta(200, r, corta=corta)


# -- TabPFN: una biblioteca que pide iniciar sesión como la de verdad ------------------------

TABPFN = {
    "tabpfn/__init__.py": "",
    "tabpfn/constants.py": "class ModelVersion(str): pass\n",
    # lo mismo que la 10.5: hace falta terminal, abre el navegador y espera a que la web responda
    "tabpfn/browser_auth.py": """
import http.server, json, os, select, sys, threading, urllib.request
SITE = json.load(open(os.path.join(os.path.dirname(__file__), "site.json")))["url"]
TOKEN = os.path.join(os.path.expanduser("~"), ".cache", "tabpfn", "auth_token")
def ensure_license_accepted(hf_repo_id):
    if os.path.exists(TOKEN): return True
    if not sys.stdin.isatty(): raise RuntimeError("There is no interactive terminal available.")
    got, done = [None], threading.Event()
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            got[0] = self.path.split("token=")[1]; self.send_response(200); self.end_headers()
            done.set()
        def log_message(self, *a): pass
    s = http.server.HTTPServer(("127.0.0.1", 0), H); s.timeout = .05
    def serve():
        while not done.is_set(): s.handle_request()
    threading.Thread(target=serve, daemon=True).start()
    urllib.request.urlopen(SITE + "/login?repo=%s&callback=http://127.0.0.1:%d"
                           % (hf_repo_id, s.server_address[1])).read()       # el navegador
    while not done.is_set():
        if select.select([sys.stdin], [], [], .05)[0] and not sys.stdin.readline():
            break
    if got[0] is None: raise RuntimeError("There is no interactive terminal available.")
    if got[0] == "mala": raise RuntimeError("You are logged in, but the license has not been accepted.")
    os.makedirs(os.path.dirname(TOKEN), exist_ok=True)
    with open(TOKEN, "w") as f: f.write(got[0])
    return True
""",
    "tabpfn/model_loading.py": """
import urllib.request
from .browser_auth import SITE, ensure_license_accepted
def download_model(to, *, version, which, model_name=None):
    try:
        ensure_license_accepted("x")
        to.write_bytes(urllib.request.urlopen(SITE + "/w/" + model_name).read())
        return "ok"
    except Exception as e: return [e]
"""}


class HuggingFace(Servidor):
    """La lista de modelos de Hugging Face: filtra por la tarea principal (``pipeline_tag``) o por
    todas las etiquetas (``filter``), y por palabras, y va por páginas.

    ``fallan``: ``{tarea o repositorio: Respuesta o excepción}``. También da la ficha de cada uno,
    con unos pesos de ``pesos[repositorio]`` bytes; espera a ``deja``, si lo hay.
    """
    def __init__(self, modelos, pagina=100):
        super().__init__({})
        self.modelos, self.pagina, self.fallan = modelos, pagina, {}
        self.pesos, self.deja = {}, None

    def _ficha(self, repo):
        if self.deja is not None:
            self.deja.wait(10)
        r = self.fallan.get(repo)
        if isinstance(r, Exception):
            raise r
        m = next((m for m in self.modelos if m["id"] == repo), None)
        if r is not None or m is None:
            return r or Respuesta(404)
        lic = next((t[8:] for t in m["tags"] if t.startswith("license:")), None)
        return Respuesta(200, json.dumps(dict(
            m, sha="b" * 40, cardData={"license": lic} if lic else {}, siblings=[
                {"rfilename": "config.json", "size": 20, "blobId": "c" * 40},
                {"rfilename": "model.safetensors", "size": self.pesos.get(repo, 5 * 10 ** 6),
                 "lfs": {"sha256": "d" * 64}}])).encode())

    def request(self, method, url, headers=None, **kw):
        self.pedidas.append((url, dict(headers or {})))
        q = parse_qs(urlsplit(url).query)
        if "blobs" in q:
            return self._ficha(url.split("/api/models/")[1].split("?")[0])
        principal, filtro = q.get("pipeline_tag", [None])[0], q.get("filter", [None])[0]
        tarea, desde = principal or filtro, int(q.get("cursor", ["0"])[0])
        r = self.fallan.get(tarea)
        if isinstance(r, Exception):
            raise r
        if r is not None:
            return r
        van = sorted((m for m in self.modelos if q.get("search", [""])[0] in m["id"] and
                      principal in (None, m["pipeline_tag"]) and
                      filtro in (None, m["pipeline_tag"], *m["tags"])), key=lambda m: -m["downloads"])
        pide = {"id", *q.get("expand[]", ())}         # como el de verdad: solo lo que se pide
        van = [{k: v for k, v in m.items() if k in pide} for m in van]
        hasta = desde + min(self.pagina, int(q["limit"][0]))
        sigue = {} if hasta >= len(van) else {"Link": '<%s&cursor=%d>; rel="next"' % (
            re.sub(r"&cursor=\d+", "", url), hasta)}
        return Respuesta(200, json.dumps(van[desde:hasta]).encode(), sigue)
