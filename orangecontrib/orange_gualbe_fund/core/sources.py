# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Hugging Face: buscar, ver por dentro sin descargar y descargar al almacén."""
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from urllib.parse import quote, urlencode

from . import adapters, safetensors
from .areas import areas_of
from .catalog import (CLASSIFICATION, DATA_KINDS, DIRECT, EMBEDDING, FORECAST, GATED, IMAGE, LOGIN,
                      REGRESSION, SERIES, TABLE, ZERO_SHOT, Entry, Licence, RemoteFile,
                      check_entry)
from .engine import READY, EngineError
from .files import free_space
from .http import Digest, Http, SourceError
from .store import ACTIVE, ALLOWED, BASE, Store, StoreError, new_manifest

API = "https://huggingface.co/api/models"
# Licencias que dejan usar el modelo para cualquier cosa. Las demás, también las que no se
# reconocen, se tratan como restringidas: se enseñan y se piden aceptar.
FREE = {"apache-2.0": "Apache-2.0", "mit": "MIT", "bsd-3-clause": "BSD-3-Clause",
        "bsd-2-clause": "BSD-2-Clause", "cc0-1.0": "CC0-1.0", "cc-by-4.0": "CC-BY-4.0",
        "isc": "ISC", "unlicense": "Unlicense"}
TASK_OF = {"tabular-classification": (TABLE, (CLASSIFICATION,)),
           "tabular-regression": (TABLE, (REGRESSION,)),
           "time-series-forecasting": (SERIES, (FORECAST,)),
           "image-classification": (IMAGE, (CLASSIFICATION, EMBEDDING)),
           "image-feature-extraction": (IMAGE, (EMBEDDING,)),
           "zero-shot-image-classification": (IMAGE, (ZERO_SHOT, EMBEDDING))}
PIPELINES = tuple(TASK_OF)
REPORTS = 6                       # como mucho, conjuntos con resultados que se nombran


class LoginRequired(SourceError):
    """El modelo se consigue con la vía de sus autores, no con una descarga directa."""


# -- búsqueda en vivo --------------------------------------------------------------------

@dataclass(frozen=True)
class Found:
    """Lo traído de una búsqueda. ``more`` es por dónde seguir en cada tarea: vacío, no hay más.
    Una tarea que ha fallado está en ``failures`` y sigue en ``more``, para volver a pedirla."""
    rows: list
    more: dict = field(default_factory=dict)          # {tarea: dirección}
    failures: dict = field(default_factory=dict)      # {tarea: error}


def search(http, text="", pipeline=None, limit=100, should_stop=None, after=None):
    """``Found`` con modelos de Hugging Face, los más descargados primero, sin sus ficheros.

    Filtra el servidor: sin ``pipeline`` se pregunta a la vez por cada tarea. Trae hasta ``limit``
    de cada una; con ``after``, lo que devolvió la vez anterior, trae los siguientes y los une. Si
    fallan todas, es un error.

    Con ``pipeline`` salen también los que la declaran sin ser su tarea principal.

    Cada fila es un dict: ``repo``, ``data``, ``tasks``, ``declared`` (lo que declaran sus autores,
    como en ``Entry``), ``areas`` (``areas.areas_of``), ``reports`` (con qué conjuntos dicen ellos
    haberlo medido), ``licence``, ``restricted``,
    ``downloads``, ``updated``, ``size`` (bytes según la lista, aproximados, o ``None`` si no lo
    dice), ``safe`` (si ofrece los pesos en formato seguro; ``None``, no se sabe), ``access`` y
    ``adapter`` (``None`` si todavía no se sabe usar).
    """
    if pipeline is not None and pipeline not in TASK_OF:
        raise ValueError(pipeline)
    if after is not None:
        pages = after.more
    else:
        pages = {k: _first_page(text, k, limit, "filter" if pipeline else "pipeline_tag")
                 for k in ([pipeline] if pipeline else PIPELINES)}
    if not pages:
        return after
    http.session                         # se crea aquí, no en varios hilos a la vez
    with ThreadPoolExecutor(len(pages), "fund-search") as pool:
        jobs = {k: pool.submit(_page, http, url, should_stop) for k, url in pages.items()}
    rows, more, failures = {m["repo"]: m for m in after.rows} if after is not None else {}, {}, {}
    for k, job in jobs.items():
        try:
            new, following = job.result()
        except SourceError as e:
            failures[k], more[k] = e, pages[k]
            continue
        for m in new:
            rows.setdefault(m["repo"], m)
        if following:
            more[k] = following
    if len(failures) == len(pages):
        raise next(iter(failures.values()))
    return Found(sorted(rows.values(), key=lambda m: -(m["downloads"] or 0)), more, failures)


def _first_page(text, pipeline, limit, by):
    """``by``: ``pipeline_tag`` mira solo la tarea principal, y ``filter``, todas las etiquetas.
    Preguntando por todas las tareas, con la principal ya salen todos, y ninguno de otra cosa."""
    query = [("sort", "downloads"), ("limit", max(1, min(int(limit), 100))),
             (by, pipeline)]
    if text.strip():
        query.append(("search", text.strip()[:100]))
    return API + "?" + urlencode(query + [("expand[]", f) for f in (
        "downloads", "lastModified", "gated", "library_name", "tags", "pipeline_tag", "private",
        "safetensors", "siblings", "model-index")])


def _page(http, url, should_stop):
    """``(filas, dirección de la página siguiente o None)``."""
    found, headers = http.json(url, should_stop, headers=True)
    if not isinstance(found, list) or not all(isinstance(m, dict) and "id" in m for m in found):
        raise SourceError("The server sent an answer that cannot be read.")
    rows = []
    for m in found:
        if m.get("private") or m.get("pipeline_tag") not in TASK_OF:
            continue
        tags = [t for t in m.get("tags") or [] if isinstance(t, str)]
        data, tasks, declared = _declared(m["pipeline_tag"], tags)
        names = [t[8:] for t in tags if t.startswith("license:")]
        rows.append({"repo": m["id"], "data": data, "tasks": tasks, "declared": declared,
                     "areas": areas_of(m["id"], tags), "reports": _reports(m.get("model-index")),
                     "licence": names[0] if names else None,
                     "restricted": not names or names[0] not in FREE,
                     "downloads": m.get("downloads"), "updated": m.get("lastModified"),
                     "size": _listed_size(m), "safe": _listed_safe(m),
                     "access": GATED if m.get("gated") else DIRECT,
                     "adapter": guess_adapter(m.get("library_name"), tags)})
    following = re.search(r'<([^<>]+)>\s*;\s*rel="?next\b', headers.get("Link") or "")
    following = following and following[1]
    return rows, following if following and following.startswith(API + "?") \
        and following != url else None


def _declared(pipeline, tags):
    """``(datos, tareas, lo declarado)`` de un modelo. La tarea principal dice de qué datos es; las
    demás van en las etiquetas. En imágenes, lo que se puede hacer sale solo de la principal: otra
    declarada se enseña, pero quizá el adaptador no sepa hacerla."""
    data, tasks = TASK_OF[pipeline]
    also = [TASK_OF[t] for t in PIPELINES if t == pipeline or t in tags]
    if data != IMAGE:
        tasks = tuple(t for d, (t, *_) in also if d == data)
    kinds = [data] + [d for d in DATA_KINDS if d != data]
    declared = tuple((k, tuple(t for d, (t, *_) in also if d == k)) for k in kinds)
    return data, tasks, tuple(d for d in declared if d[1])


def _reports(index):
    """Nombres de los conjuntos con resultados en su ficha: los dan sus autores, sin comprobar."""
    names = []
    for m in index if isinstance(index, list) else ():
        for r in (m.get("results") if isinstance(m, dict) else None) or ():
            data = r.get("dataset") if isinstance(r, dict) else None
            name = data.get("name") if isinstance(data, dict) else None
            if isinstance(name, str) and name.strip() and name.strip()[:80] not in names:
                names.append(name.strip()[:80])
    return tuple(names[:REPORTS])


def _listed_size(m):
    about = m.get("safetensors")
    total = about.get("totalFileSize") if isinstance(about, dict) else None
    return total if type(total) is int and total > 0 else None


def _listed_safe(m):
    """Lo mismo que exige ``describe``, sin tener que pedir su ficha."""
    names = m.get("siblings")
    if not isinstance(names, list):
        return None
    return any(_is_weights(str(f.get("rfilename"))) for f in names if isinstance(f, dict))


def _is_weights(name):
    return "/" not in name and name.endswith(".safetensors")


def guess_adapter(library, tags):
    """Con qué adaptador se puede usar un modelo que no está en el catálogo."""
    if library == "chronos-forecasting":
        return "chronos"
    if library == "timm":
        return "timm"
    if library == "transformers" and "dinov2" in tags:
        return "dinov2"
    if library == "transformers" and "siglip2" in tags:
        return "siglip"
    return None


def describe(http, repo, should_stop=None):
    """``Entry`` de cualquier modelo de Hugging Face, con su commit y sus huellas de ahora."""
    if not re.match(r"[\w.-]+/[\w.-]+\Z", repo, re.ASCII):
        raise SourceError("{} is not the name of a model.", repo[:80])
    m = http.json("%s/%s?blobs=true" % (API, quote(repo)), should_stop)
    try:
        repo = m["id"]                    # como lo escribe su autor, aunque se pida de otra forma
        card = m.get("cardData") or {}
        if m.get("pipeline_tag") not in TASK_OF:
            raise SourceError("{} is not a model for tables, series or images.", repo)
        tags = m.get("tags") or []
        data, tasks, declared = _declared(m["pipeline_tag"], tags)
        adapter = guess_adapter(m.get("library_name"), tags)
        files, unsafe = [], False
        for f in m["siblings"]:
            name = f["rfilename"]
            if "/" in name or name == "README.md" or not name.endswith(ALLOWED):
                unsafe = unsafe or name.endswith((".bin", ".ckpt", ".pt", ".pth"))
                continue
            digest = f["lfs"]["sha256"] if f.get("lfs") else "git:" + f["blobId"]
            files.append(RemoteFile(name, f["size"], digest))
        if not any(_is_weights(f.path) for f in files):
            raise SourceError("{} does not offer its weights in a safe format." if unsafe
                              else "{} has no weights to download.", repo)
        lic = card.get("license") or "unknown"
        lic = lic if isinstance(lic, str) else str(lic[0])
        texts = [f["blobId"] for f in m["siblings"] if f["rfilename"].upper().startswith("LICENSE")]
        page = "https://huggingface.co/" + repo
        entry = Entry(
            key=repo, name=repo.split("/")[1], family=m.get("library_name") or "", data=data,
            tasks=tasks, repo=repo, commit=m["sha"], files=tuple(files),
            licence=Licence(lic, FREE.get(lic) or card.get("license_name") or lic, page,
                            lic not in FREE, texts[0] if texts else m["sha"]),
            adapter=adapter, access=GATED if m.get("gated") else DIRECT,
            published=(m.get("lastModified") or "")[:10],
            parameters=(m.get("safetensors") or {}).get("total"), reviewed=False,
            areas=tuple(areas_of(repo, tags)), declared=declared)
        return check_entry(entry)
    except (KeyError, TypeError, AttributeError, IndexError, ValueError) as e:
        raise SourceError("The server sent an answer that cannot be read.") from e


# -- por dentro --------------------------------------------------------------------------

def anatomy(http, entry, should_stop=None):
    """``{fichero: Anatomy}`` leyendo solo la cabecera de cada fichero de pesos.

    Los que se distribuyen en ``.ckpt`` no tienen cabecera: no salen hasta descargarlos.
    """
    out = {}
    for f in entry.files:
        if f.path.endswith(".safetensors"):
            url = entry.url(f)
            size = safetensors.header_size(http.range(url, 0, 8, should_stop))
            header = http.range(url, 8, size, should_stop)
            out[f.target] = safetensors.parse(header, f.size - 8 - size)
    return out


# -- descarga ----------------------------------------------------------------------------

def missing(store, entry):
    """``(bytes por bajar, bytes ya guardados)`` de un modelo."""
    try:
        have = store.get(entry.version_id)["files"]
    except StoreError:
        have = {}
    kept = sum(f["size"] for f in have.values() if store.has(f["sha256"], f["size"]))
    if have and kept == sum(f["size"] for f in have.values()):
        return 0, kept
    here = sum(f.size for f in entry.files
               if not f.convert and ":" not in f.digest and store.has(f.digest, f.size))
    return entry.size - here, here


def download(store: Store, entry: Entry, http: Http = None, client=None, progress=None,
             should_stop=None):
    """Descarga un modelo y devuelve el manifiesto de su versión.

    ``progress(hecho, total)`` en bytes. Parar no pierde lo bajado. ``client`` es el proceso
    motor, que hace falta para los modelos que se distribuyen en ``.ckpt``.
    """
    http = http or Http()
    store.require_accepted(entry.licence_record())
    if entry.access == LOGIN:
        raise LoginRequired("{} is obtained by signing in with its authors.", entry.name)
    if entry.access == GATED:
        raise LoginRequired("The author of this model asks for an account: get it from its page.")
    if entry.adapter is None:
        raise SourceError("The add-on does not know how to use {} yet.", entry.name)
    if any(f.convert for f in entry.files) and client is None:
        raise SourceError("Install the engine before downloading {}.", entry.name)
    damaged = _damaged(store, entry, should_stop)
    if damaged is not None and not damaged:
        return store.get(entry.version_id)
    todo, here = missing(store, entry)
    if todo * 1.1 > free_space(store.root):
        raise StoreError("There is not enough free space: {} MB are needed.", todo >> 20)
    folder = store.folder("downloads")
    done, paths = 0, {}
    wanted = [f for f in entry.files if not damaged or f.target in damaged
              or any(n.startswith(f.target + ".") for n in damaged)]     # los convertidos
    total = sum(f.size for f in wanted)
    for f in wanted:
        plain = ":" not in f.digest and not f.convert
        if plain and store.has(f.digest, f.size):
            paths[f.path] = (f.digest, f.size)
        else:
            path = os.path.join(folder, f.digest.replace(":", "-"))
            http.download(entry.url(f), path, f.size, f.digest,
                          progress and (lambda n, base=done: progress(base + n, total)),
                          should_stop)
            paths[f.path] = path
        done += f.size
        if progress:
            progress(done, total)
    with store.staging() as tmp:
        contents = {}
        for n, f in enumerate(wanted):
            if f.convert:
                target = os.path.join(tmp, str(n))
                os.mkdir(target)
                contents.update(client.convert(f.convert, paths[f.path], target, f.name,
                                               should_stop=should_stop))
            else:
                contents[f.target] = paths[f.path]
        if damaged:
            for name in damaged:
                if not isinstance(contents[name], tuple):
                    store.restore(entry.version_id, name, contents[name])
            m = store.get(entry.version_id)
        else:
            m = _save(store, entry, contents, should_stop)
    for path in paths.values():               # las que ya estaban o se han convertido
        if isinstance(path, str) and os.path.exists(path):
            os.remove(path)
    return m


def _save(store, entry, contents, should_stop):
    return store.add(new_manifest(
        entry.name, entry.adapter, entry.tasks, entry.licence_record(), kind=BASE,
        state=ACTIVE, origin=entry.origin(), forbids=list(entry.forbids),
        options=dict(entry.options)), contents, entry.version_id, should_stop)


def sign_in(store, entry, engine, client, converter, progress=None, should_stop=None):
    """Consigue un modelo de acceso ``LOGIN`` por la vía de sus autores (``Models.sign_in``).

    ``client`` es un proceso motor con red, solo para esto; ``converter``, el de siempre. La sesión
    la lleva la biblioteca de los autores: por aquí no pasa ninguna credencial.
    """
    store.require_accepted(entry.licence_record())
    if entry.access != LOGIN:
        raise ValueError(entry.key)
    if engine.status(adapters.get(entry.adapter).extra) != READY:
        raise EngineError("{} needs one more part of the engine: install it first.", entry.family)
    damaged = _damaged(store, entry, should_stop)
    if damaged is not None and not damaged:
        return store.get(entry.version_id)
    if entry.size * 2.2 > free_space(store.root):           # lo bajado y lo convertido
        raise StoreError("There is not enough free space: {} MB are needed.",
                         int(entry.size * 2.2) >> 20)
    with store.staging() as tmp:
        client.request("obtain", {
            "adapter": entry.adapter, "options": entry.options, "repo": entry.repo,
            "files": {f.path: f.size for f in entry.files}, "folder": tmp}, None, progress,
            should_stop)
        contents = {}
        for n, f in enumerate(entry.files):
            path = os.path.join(tmp, f.path)
            digest = Digest(f.digest, f.size)
            with open(path, "rb") as source:
                for block in iter(lambda: source.read(1 << 20), b""):
                    digest.update(block)
            if not digest.matches():
                raise SourceError("Its authors have changed {} since it was reviewed: update the "
                                  "add-on.", entry.name)
            if f.convert:
                target = os.path.join(tmp, str(n))
                os.mkdir(target)
                contents.update(converter.convert(f.convert, path, target, f.name,
                                                  should_stop=should_stop))
            else:
                contents[f.target] = path
        if damaged:
            for name in damaged:
                store.restore(entry.version_id, name, contents[name])
            return store.get(entry.version_id)
        return _save(store, entry, contents, should_stop)


def _damaged(store, entry, should_stop):
    """``None`` si el modelo no está guardado; si lo está, qué ficheros hay que reponer."""
    try:
        store.get(entry.version_id)
    except StoreError:
        return None
    return store.verify(entry.version_id, should_stop)
