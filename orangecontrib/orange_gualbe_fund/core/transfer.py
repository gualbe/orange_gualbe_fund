# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Exportar e importar versiones en un zip.

    manifest.json           la versión y su modelo base
    README.txt              ficha legible: qué es, de dónde sale y con qué licencia
    files/version/<nombre>  ficheros de la versión
    files/base/<nombre>     los del modelo base, si se incluyen

Al importar no se cree nada de lo que dice el zip: el contenido tiene que ser exactamente el
declarado, ni un fichero más, y con sus tamaños y huellas. Un modelo del catálogo se reconoce por
la huella de sus pesos aunque el zip no diga de dónde sale; unos pesos modificados, no.
"""
import copy
import hashlib
import json
import os
import stat
import zipfile

from ..i18n import LocalizedMessage
from . import files as fs
from . import safetensors
from .cancel import check
from .store import ACTIVE, BASE, DRAFT, StoreError, check_manifest

FORMAT = 1
EXTENSION = ".fundmodel"
MAX_MANIFEST = 4 << 20
MAX_BYTES = 64 << 30
MAX_FILES = 200
_BLOCK = 1 << 20


def _card(m, base, with_base):
    """Ficha en los dos idiomas: quien reciba el zip puede no tener el add-on."""
    origin = m["origin"] or (base or {}).get("origin") or {}
    lic = m["licence"]
    row = lambda en, es, v: "%s / %s: %s" % (en, es, v)
    out = [m["name"], "=" * len(m["name"]), "",
           row("Version", "Versión", m["number"]), row("State", "Estado", m["state"]),
           row("Tasks", "Tareas", ", ".join(m["tasks"])),
           row("Origin", "Origen", origin.get("repo") or "-"),
           row("Exact commit", "Commit exacto", origin.get("commit") or "-"),
           row("Licence", "Licencia", "%s %s" % (lic.get("name") or lic["id"],
                                                 lic.get("url") or ""))]
    if base:
        out.append(row("Base model", "Modelo base", base["name"] + (
            "" if with_base else " (not included / no incluido)")))
    if lic["restricted"]:
        out += ["", "RESTRICTED USE: read the terms of the licence before using or sharing "
                "this model.", "USO RESTRINGIDO: lee las condiciones de la licencia antes de "
                "usar o compartir este modelo."]
    if "distribution" in m["forbids"]:
        out += ["", "The licence does not let you share this model.",
                "La licencia no permite compartir este modelo."]
    if m["notes"]:
        out += ["", m["notes"]]
    return "\n".join(out) + "\n"


def export_version(store, version, path, include_base=True, progress=None, should_stop=None):
    """Guarda una versión en ``path``. Devuelve los avisos que hay que enseñar."""
    m = store.get(version)
    base = store.get(m["base"]) if m["base"] else None
    parts = [("version", m)] + ([("base", base)] if base and include_base else [])
    total = sum(f["size"] for _, p in parts for f in p["files"].values())
    done, partial = 0, path + ".part"
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            z.writestr("manifest.json", json.dumps(
                {"format": FORMAT, "version": m, "base": base}, ensure_ascii=False, indent=1))
            z.writestr("README.txt", _card(m, base, include_base))
            for part, p in parts:
                for name, f in p["files"].items():
                    info = zipfile.ZipInfo("files/%s/%s" % (part, name))
                    info.file_size = f["size"]
                    digest = hashlib.sha256()
                    try:
                        source = open(store.object_path(f["sha256"]), "rb")
                    except FileNotFoundError:
                        raise StoreError("The file {} of the model is missing. Download it "
                                         "again.", name) from None
                    with source, z.open(info, "w") as out:
                        while True:
                            check(should_stop)
                            block = source.read(_BLOCK)
                            if not block:
                                break
                            out.write(block)
                            digest.update(block)
                            done += len(block)
                            if progress:
                                progress(done, total)
                    if digest.hexdigest() != f["sha256"]:
                        raise StoreError("The file {} of the model is damaged. Download it "
                                         "again.", name)
        os.replace(partial, path)
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    return export_warnings(m, base, include_base)


def export_warnings(m, base=None, include_base=True):
    """Lo que hay que decir a quien exporta una versión, antes y después de hacerlo."""
    warnings = []
    if "distribution" in m["forbids"]:
        warnings.append(LocalizedMessage(
            "The licence of this model ({}) does not let you share it: keep this file for your own "
            "use.", m["licence"].get("name") or m["licence"]["id"]))
    elif m["licence"]["restricted"]:
        warnings.append(LocalizedMessage(
            "This model has a restricted licence ({}): it also applies to whoever receives "
            "this file.", m["licence"].get("name") or m["licence"]["id"]))
    if base and not include_base:
        warnings.append(LocalizedMessage(
            "To use this file, the other computer needs the model {}.", base["name"]))
    return warnings


class _Damaged(StoreError):
    def __init__(self):
        super().__init__("The file is damaged or is not an exported model.")


def _read_manifest(z):
    try:
        info = z.getinfo("manifest.json")
        if info.file_size > MAX_MANIFEST:
            raise _Damaged()
        with z.open(info) as f:
            spec = json.loads(f.read(MAX_MANIFEST + 1).decode("utf-8"))
        fs.to_json(spec)                       # NaN, infinitos...: no se podría guardar
        if spec["format"] > FORMAT:
            raise StoreError("This model needs a newer version of the add-on.")
        m, base = spec["version"], spec["base"]
        check_manifest(m)
        if base is not None:
            check_manifest(base)
            if base["base"] is not None:
                raise _Damaged()
        if (m["base"] is None) != (base is None) or (base and base["id"] != m["base"]):
            raise _Damaged()
        return m, base
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError) as e:
        raise _Damaged() from e


def _check_entries(z, m, base, max_bytes):
    """El zip tiene justo lo que declara su manifiesto. Devuelve qué partes trae."""
    entries = z.infolist()
    names = [i.filename for i in entries]
    if len(names) > MAX_FILES or len(set(names)) != len(names):
        raise _Damaged()
    wanted = {"files/version/" + n: f for n, f in m["files"].items()}
    with_base = base is not None and any(n.startswith("files/base/") for n in names)
    if with_base:
        wanted.update({"files/base/" + n: f for n, f in base["files"].items()})
    extra = set(names) - set(wanted) - {"manifest.json", "README.txt"}
    if extra:
        raise StoreError("The file contains something that should not be there: {}.",
                         sorted(extra)[0][:80])
    if set(wanted) - set(names):
        raise _Damaged()
    for i in entries:
        kind = i.external_attr >> 16
        if i.flag_bits & 1 or i.is_dir() or (stat.S_IFMT(kind) not in (0, stat.S_IFREG)) \
                or i.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise _Damaged()
        if i.filename in wanted and i.file_size != wanted[i.filename]["size"]:
            raise StoreError("The size of {} is not the declared one.", i.filename[:80])
    total = sum(f["size"] for f in wanted.values())
    if total > max_bytes:
        raise StoreError("The file is larger than {} MB.", max_bytes >> 20)
    return with_base, total


def _extract(z, part, m, folder, step, should_stop):
    out = {}
    for n, (name, f) in enumerate(m["files"].items()):
        path = os.path.join(folder, "%s-%d" % (part, n))      # el nombre del zip no se usa
        digest, left = hashlib.sha256(), f["size"]
        with z.open("files/%s/%s" % (part, name)) as source, open(path, "wb") as target:
            while True:
                check(should_stop)
                block = source.read(min(_BLOCK, left + 1))
                if not block:
                    break
                left -= len(block)
                if left < 0:
                    raise StoreError("The size of {} is not the declared one.", name)
                digest.update(block)
                target.write(block)
                step(len(block))
        if left or digest.hexdigest() != f["sha256"]:
            raise StoreError("The file {} does not match its checksum.", name)
        if name.lower().endswith(".safetensors"):
            safetensors.read(path)
        elif name.lower().endswith(".json"):
            try:
                fs.read_json(path)
            except (ValueError, RecursionError) as e:
                raise _Damaged() from e
        out[name] = path
    return out


def import_version(store, path, known=None, progress=None, should_stop=None,
                   max_bytes=MAX_BYTES, by_weights=None):
    """Guarda en el almacén la versión de un zip y devuelve su manifiesto.

    ``known(origin)``: entrada del catálogo de ese origen, o ``None``. El catálogo manda sobre
    lo que diga el zip: ni un modelo restringido puede llegar como libre, ni unos pesos
    cambiados hacerse pasar por los de sus autores. ``by_weights(huellas)``: entrada del catálogo a
    la que pertenecen unos pesos, o ``None``; vale para los que no dicen su origen o lo inventan.
    """
    done = [0]
    try:
        with zipfile.ZipFile(path) as z:
            m, base = _read_manifest(z)
            with_base, total = _check_entries(z, m, base, max_bytes)
            for part in (base, m):
                if part is not None:
                    _apply_catalogue(part, known, by_weights)
            if base is not None:
                m["forbids"] = sorted(set(m["forbids"]) | set(base["forbids"]))
                if base["licence"]["restricted"]:
                    m["licence"] = copy.deepcopy(base["licence"])
            store.require_accepted(m["licence"])
            if total * 1.05 > fs.free_space(store.root):
                raise StoreError("There is not enough free space: {} MB are needed.",
                                 total >> 20)

            def step(n):
                done[0] += n
                if progress:
                    progress(done[0], total)
            with store.staging() as folder:
                contents = _extract(z, "version", m, folder, step, should_stop)
                if with_base:
                    extracted = _extract(z, "base", base, folder, step, should_stop)
                    m["base"] = _add(store, base, extracted, known, by_weights,
                                     should_stop)["id"]
                elif base is not None:
                    m["base"] = _find_base(store, base)
                return _add(store, m, contents, known, by_weights, should_stop)
    except (zipfile.BadZipFile, NotImplementedError, EOFError, RuntimeError,
            UnicodeDecodeError) as e:
        raise _Damaged() from e


def _entries(m, known, by_weights):
    """Las fichas del catálogo que corresponden a una versión: por su origen y por sus pesos.

    Las huellas del manifiesto valen, porque al extraer se comprueba que el contenido las tiene.
    """
    return (known(m["origin"]) if known and m["origin"] else None,
            by_weights([f["sha256"] for f in m["files"].values()]) if by_weights else None)


def _apply_catalogue(m, known, by_weights):
    entries = [e for e in _entries(m, known, by_weights) if e is not None]
    for entry in entries:
        m["forbids"] = sorted(set(m["forbids"]) | set(entry.forbids))
    if entries:                  # si no coinciden, manda la que tiene condiciones
        m["licence"] = max(entries, key=lambda e: e.licence.restricted).licence_record()


def _same(a, b):
    return {n: f["sha256"] for n, f in a["files"].items()} == \
        {n: f["sha256"] for n, f in b["files"].items()}


def _find_base(store, base):
    for candidate in store.versions():
        if _same(candidate, base):
            return candidate["id"]
    error = StoreError("This version needs the model {}: download it first.", base["name"])
    error.origin = base["origin"]
    raise error


def _add(store, m, contents, known, by_weights, should_stop):
    entry, same = _entries(m, known, by_weights)
    for here in store.versions():
        if here["base"] == m["base"] and here["adapter"] == m["adapter"] and _same(here, m):
            return here                                       # ya estaba
    m = copy.deepcopy(m)
    m["imported"] = {"number": m["number"], "id": m["id"], "parent": m["parent"]}
    m["parent"] = None
    m.pop("previous", None)
    # lo que se midió en otro sitio se enseña, pero no demuestra nada aquí
    m["metrics"] = [dict(r, imported=True) for r in m["metrics"] if isinstance(r, dict)]
    if m["kind"] == BASE:
        reviewed = entry is not None and entry.reviewed
        if reviewed and not entry.matches(contents):
            raise StoreError("These are not the original weights of {}.", entry.name)
        if not reviewed and same is not None and same.matches(contents):
            entry, reviewed = same, True                     # es ese modelo, diga lo que diga
        if reviewed:                                         # igual que si se hubiera descargado
            m.update(name=entry.name, adapter=entry.adapter, tasks=list(entry.tasks),
                     options=dict(entry.options), origin=entry.origin(), state=ACTIVE)
        # fuera del catálogo no se puede confirmar, así que no lleva el nombre de una descarga
        version = entry.version_id if reviewed else None
    else:
        version = None
        m["state"] = DRAFT
    return store.add(m, contents, version, should_stop)
