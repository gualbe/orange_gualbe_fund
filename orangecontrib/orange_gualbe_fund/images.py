# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Imágenes en tablas de Orange: qué columna las lleva, leer una carpeta y representarlas.

La columna lleva las marcas de Image Analytics (``type`` = ``image`` y ``origin``), así que las
tablas valen en los dos sentidos. No hace falta tenerlo instalado.
"""
import io
import os
import pickle
import threading
import uuid
from collections import OrderedDict
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np

from Orange.data import DiscreteVariable, Domain, StringVariable, Table, Variable

from . import runtime
from .core.adapters.base import ModelError
from .core.cancel import check
from .core.files import read_json, write_json
from .i18n import LocalizedMessage

EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".heif",
              ".hif")
MAX_CACHE = 256 << 20
MAX_IMAGES = 200000
BATCH = 256                       # al parar se conserva lo de las tandas acabadas
FOLDERS = "folders.json"


# -- tablas ----------------------------------------------------------------------------------

def image_variables(domain):
    """Columnas de texto que pueden llevar imágenes: primero, las marcadas como tales."""
    found = [v for v in domain.metas + domain.variables
             if isinstance(v, StringVariable)
             or v.is_discrete and v.attributes.get("type") == "image"]
    return sorted(found, key=lambda v: v.attributes.get("type") != "image")


def columns(data):
    """Las columnas que de verdad llevan imágenes: las marcadas o, si no hay, las que por sus
    valores lo parezcan."""
    found = image_variables(data.domain)
    marked = [v for v in found if v.attributes.get("type") == "image"]
    if marked:
        return marked
    out = []
    for v in found:
        some = [str(t) for t in data.get_column(v)[:50] if str(t) not in ("", "?", "nan")]
        if some and all(t.lower().endswith(EXTENSIONS) for t in some):
            out.append(v)
    return out


def find_variable(data, name=""):
    """La columna de imágenes ``name`` o, si no se dice, la que lo parezca. O ``None``."""
    if name:
        return next((v for v in image_variables(data.domain) if v.name == name), None)
    return next(iter(columns(data)), None)


def paths(data, var):
    """Ruta de cada imagen; ``None`` si falta o no es un fichero de este ordenador."""
    origin, out = str(var.attributes.get("origin") or ""), []
    column = data.get_column(var)
    for value in column:
        text = "" if value is None else (
            ("" if value != value else var.values[int(value)]) if var.is_discrete else str(value))
        if text in ("", "?", "nan"):
            out.append(None)
            continue
        kind = urlparse(text).scheme
        if kind == "file":
            text = url2pathname(urlparse(text).path)
        elif len(kind) > 1:                      # una letra es una unidad de Windows
            out.append(None)
            continue
        else:
            base = origin
            if urlparse(origin).scheme == "file":
                base = url2pathname(urlparse(origin).path)
            elif len(urlparse(origin).scheme) > 1:
                out.append(None)
                continue
            text = os.path.join(base, text)
        out.append(os.path.normpath(text))
    return out


def read_folder(folder, should_stop=None):
    """Tabla con las imágenes de una carpeta. Cada subcarpeta es una clase.

    Si solo hay imágenes sueltas, la tabla no lleva clase. No abre las imágenes.
    """
    if not os.path.isdir(folder):
        raise ModelError("The folder {} does not exist.", folder)
    rows = []
    for here, folders, names in os.walk(folder):
        check(should_stop)
        folders[:] = sorted(d for d in folders if not d.startswith("."))
        inside = os.path.relpath(here, folder)
        label = None if inside == os.curdir else inside.split(os.sep)[0]
        for n in sorted(names):
            if n.lower().endswith(EXTENSIONS) and not n.startswith("."):
                rows.append((label, os.path.normpath(os.path.join(inside, n))))
        if len(rows) > MAX_IMAGES:
            raise ModelError("There are more than {} images in the folder.", MAX_IMAGES)
    if not rows:
        raise ModelError("There are no images in {}.", folder)
    labels = sorted({r for r, _ in rows if r is not None})
    name, image = StringVariable("image name"), StringVariable("image")
    image.attributes = {"type": "image", "origin": os.path.abspath(folder)}
    target = DiscreteVariable("category", labels) if labels else None
    y = np.array([labels.index(r) if r is not None else np.nan for r, _ in rows], dtype=float)
    metas = np.array([[os.path.splitext(os.path.basename(p))[0], p] for _, p in rows],
                     dtype=object)
    table = Table.from_numpy(Domain([], target, [name, image]), np.empty((len(rows), 0)),
                             y if target else None, metas)
    table.name = os.path.basename(os.path.normpath(folder))
    return table


# -- los modelos guardados, sin la carpeta de las imágenes ------------------------------------

class _Without(pickle.Pickler):
    """Quita ``origin`` de toda variable que encuentre, también de las que otras llevan dentro
    para calcularse (una clase sacada del nombre del fichero, por ejemplo)."""
    found = False

    def reducer_override(self, obj):
        if not isinstance(obj, Variable) or "origin" not in obj.attributes:
            return NotImplemented
        self.found = True
        make, args, state = obj.__reduce__()
        kept = {k: v for k, v in obj.attributes.items() if k != "origin"}
        return make, args, dict(state, attributes=kept)


def without_origin(state):
    """El estado de un modelo que se va a guardar, sin la carpeta de la que salieron las imágenes:
    es una ruta de este ordenador, y al predecir se usa la de los datos nuevos."""
    known = {k: v for k, v in state.items() if isinstance(v, (Domain, Variable))}
    out = io.BytesIO()
    pickler = _Without(out, pickle.HIGHEST_PROTOCOL)
    pickler.dump(known)
    if not pickler.found:
        return state
    return dict(state, **pickle.loads(out.getvalue()))      # lo acabamos de escribir nosotros


# -- la carpeta elegida, sin su ruta en el flujo ------------------------------------------------

def remember_folder(folder, workflow_folder=None):
    """Lo que se guarda en el flujo de una carpeta: su nombre, una clave y, si está dentro de la
    del flujo, dónde. La ruta completa se queda en este ordenador, en la carpeta del add-on."""
    folder = os.path.abspath(folder)
    path = os.path.join(runtime.models().store.root, FOLDERS)
    known = _known_folders(path)
    key = next((k for k, v in known.items() if v == folder), None)
    if key is None:
        key = uuid.uuid4().hex
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_json(path, {**known, key: folder})
    return {"name": os.path.basename(folder), "key": key,
            "inside": inside_of(folder, workflow_folder)}


def inside_of(folder, workflow_folder):
    if workflow_folder:
        try:
            inside = os.path.relpath(folder, workflow_folder)
        except ValueError:                       # en otra unidad de Windows
            return ""
        if inside.split(os.sep)[0] != os.pardir:
            return inside.replace(os.sep, "/")
    return ""


def _known_folders(path):
    try:
        found = read_json(path)
        return {k: v for k, v in found.items() if isinstance(v, str)}
    except (OSError, ValueError, AttributeError):
        return {}


def recall_folder(saved, workflow_folder=None):
    """La ruta de una carpeta guardada en un flujo, o ``None`` si aquí no se sabe cuál es."""
    if saved["inside"] and workflow_folder:
        folder = os.path.normpath(os.path.join(workflow_folder, saved["inside"]))
        if os.path.isdir(folder) and inside_of(folder, workflow_folder):
            return folder
    return _known_folders(os.path.join(runtime.models().store.root, FOLDERS)).get(saved["key"])


# -- representación ----------------------------------------------------------------------------

class _Cache:
    """Representaciones ya calculadas en esta sesión: con 10 particiones, se calculan una vez."""

    def __init__(self, limit=MAX_CACHE):
        self.limit, self.used = limit, 0
        self.rows, self.lock = OrderedDict(), threading.Lock()

    def get(self, key):
        with self.lock:
            if key in self.rows:
                self.rows.move_to_end(key)
                return self.rows[key]
            return None

    def put(self, key, row):
        with self.lock:
            if key not in self.rows:
                self.rows[key] = row
                self.used += row.nbytes + 200
                while self.used > self.limit and len(self.rows) > 1:
                    self.used -= self.rows.popitem(last=False)[1].nbytes + 200

    def clear(self):
        with self.lock:
            self.rows.clear()
            self.used = 0


cache = _Cache()


def _stamp(path):
    try:
        s = os.stat(path)
        return s.st_mtime_ns, s.st_size
    except OSError:
        return None


def digests(files):
    """La huella del contenido de cada imagen."""
    from .core.files import sha256_file
    return [sha256_file(f) for f in files]


def embed(ref, files, device="auto"):
    """``(matriz, fallos)``: una fila por imagen, con NaN en las que fallan.

    ``fallos`` es ``[(número, LocalizedMessage)]``. Una imagen que ya se representó con esa
    versión, y no ha cambiado, no se vuelve a calcular.
    """
    if not ref.embeds:
        raise ModelError("{} does not give a representation of the images.", ref.name)
    keys = [None if p is None else (ref.version, p, _stamp(p)) for p in files]
    rows = [None if k is None else cache.get(k) for k in keys]
    failures = {i: LocalizedMessage("There is no image file of this computer in this row.")
                for i, p in enumerate(files) if p is None}
    first = {}
    for i, k in enumerate(keys):
        if k is not None and rows[i] is None:
            first.setdefault(k, i)
    if first:
        runtime.require(ref)
        order, fresh, wrong = list(first), {}, {}
        for a in range(0, len(order), BATCH):
            _embed_some(ref, order[a:a + BATCH], device, fresh, wrong, a, len(order))
        for i, k in enumerate(keys):
            if k is not None and rows[i] is None:
                if k in wrong:
                    failures[i] = wrong[k]
                else:
                    rows[i] = fresh[k]
    size = next((len(r) for r in rows if r is not None), 0)
    out = np.full((len(files), size), np.nan)
    for i, r in enumerate(rows):
        if r is not None:
            out[i] = r
    return out, sorted(failures.items())


def _embed_some(ref, order, device, fresh, wrong, before, total):
    """Representa una tanda y la deja en ``fresh`` y en la caché; lo que falla, en ``wrong``."""
    hooks = runtime.hooks()
    tell = hooks.get("progress")
    if tell is not None:
        hooks["progress"] = lambda stage, done, of: tell(
            stage, before + len(order) * done / of if of else 0, total if of else 0)
    answer = runtime.models().embed_images(ref.version, [k[1] for k in order], strict=False,
                                           device=device, **hooks)
    runtime.tell(answer.warnings)
    wrong.update((order[i], LocalizedMessage(text, *fmt))
                 for i, text, fmt in answer.data["failures"])
    if "embedding" in answer.arrays:
        matrix = np.asarray(answer.arrays["embedding"], dtype=np.float32)
        for i, k in enumerate(order):
            if k not in wrong:
                fresh[k] = matrix[i].copy()
                cache.put(k, fresh[k])


def explain(files, failures, limit=3):
    """Las imágenes que fallan y por qué, en una línea."""
    from .i18n import msg_text
    text = "; ".join("%s: %s" % (os.path.basename(files[i]) if files[i] else "#%d" % (i + 1),
                                 msg_text(why).rstrip("."))
                     for i, why in failures[:limit])
    return text + ("…" if len(failures) > limit else "")
