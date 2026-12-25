# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Almacén de modelos y versiones, común a todas las instalaciones de Orange del usuario.

    objects/ab/abcd…            un fichero por contenido (SHA-256): nunca se repite ni se cambia
    versions/<id>.json          manifiesto de una versión: qué es, de dónde sale y qué ficheros usa
    models/<nombre>.json        último número dado a las versiones de un modelo
    accepted/<clave>.json       condiciones de uso aceptadas, y cuándo
    downloads/                  descargas a medias, que se pueden seguir
    leases/                     versiones cargadas ahora mismo por algún proceso
    engine/                     paquetes del motor (``engine``)
    trainings/                  entrenamientos sin acabar (``training``)
    seen/                       con qué filas aprendió cada versión propia, en huellas (``seen``)

Los ficheros grandes se preparan sin cerrojo. Bajo el cerrojo solo se ponen en su sitio y se
escribe el manifiesto, que es lo que hace que existan: por eso la limpieza, que también lo
coge, no puede encontrarse un peso recién llegado y todavía sin dueño.
"""
import copy
import os
import re
import shutil
import stat
import tempfile
import time
import unicodedata
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from ..i18n import LocalizedError
from . import evaluations, seen
from . import files as fs
from .training import Trainings

SCHEMA = 1
DRAFT, VALIDATED, ACTIVE, ARCHIVED = STATES = ("draft", "validated", "active", "archived")
BASE, OWN = "base", "own"
_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,99}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_FILE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*(/[A-Za-z0-9_][A-Za-z0-9._-]*){0,3}\Z")
# Con qué contenido se puede guardar una versión: nada que se ejecute al abrirlo
ALLOWED = (".safetensors", ".json", ".txt", ".md", ".model")
_FIXED = ("schema", "id", "model", "number", "kind", "files", "created")


class StoreError(LocalizedError):
    """Operación imposible en el almacén (el mensaje dice por qué)."""


class LicenceError(StoreError):
    """Faltan por aceptar unas condiciones de uso: están en ``licence``."""

    def __init__(self, licence):
        super().__init__("Accept the terms of use of {} before downloading or importing it.",
                         licence["subject"])
        self.licence = licence


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slug(name):
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:60] or "model"


def check_file_name(name):
    """Ruta relativa sencilla, sin salidas de la carpeta y de un tipo permitido."""
    if not isinstance(name, str) or not _FILE.match(name) or ".." in name \
            or not name.lower().endswith(ALLOWED):
        raise StoreError("The file {} is not allowed in a model.", str(name)[:80])
    return name


def new_manifest(name, adapter, tasks, licence, **more):
    """Manifiesto de una versión propia, para completarlo y dárselo a ``Store.add``."""
    out = {"name": name, "kind": OWN, "state": DRAFT, "parent": None, "base": None,
           "origin": None, "licence": licence, "forbids": [], "adapter": adapter,
           "options": {}, "tasks": list(tasks), "recipe": {}, "seed": None, "data": None,
           "libraries": {}, "metrics": [], "notes": "", "imported": None, "training": None}
    unknown = set(more) - set(out)
    if unknown:
        raise TypeError(sorted(unknown))
    return dict(out, **more)


def _is_number(value):
    return type(value) in (int, float) and abs(value) < 1e300      # ni NaN ni infinito


def _is_training(t):
    """Cómo se entrenó una versión: lo que se enseña tiene que tener su forma."""
    return t is None or (
        all(type(t[k]) is int and 0 <= t[k] < 1e15 for k in ("best", "step", "gpu_bytes"))
        and _is_number(t["seconds"]) and isinstance(t["why"], str) and isinstance(t["device"], str)
        and isinstance(t["history"], list) and len(t["history"]) <= 10_000
        and all(type(h["step"]) is int and 0 <= h["step"] < 1e15 and all(h[k] is None or _is_number(h[k])
                                               for k in ("value", "loss")) for h in t["history"]))


def check_manifest(m):
    """Comprueba la forma de un manifiesto, venga del disco o de un zip."""
    try:
        if m["schema"] > SCHEMA:
            raise StoreError("This model needs a newer version of the add-on.")
        ok = (type(m["schema"]) is int and _ID.match(m["id"]) and _ID.match(m["model"])
              and type(m["number"]) is int and m["number"] >= 1
              and m["kind"] in (BASE, OWN) and m["state"] in STATES
              and isinstance(m["name"], str) and 0 < len(m["name"]) <= 200
              and all(m[k] is None or _ID.match(m[k]) for k in ("parent", "base"))
              and isinstance(m["licence"]["id"], str)
              and isinstance(m["licence"]["subject"], str)
              and type(m["licence"]["restricted"]) is bool
              and (m["origin"] is None or isinstance(m["origin"], dict))
              and isinstance(m["adapter"], str) and isinstance(m["options"], dict)
              and isinstance(m["tasks"], list) and isinstance(m["metrics"], list)
              and isinstance(m["forbids"], list) and isinstance(m["notes"], str)
              and isinstance(m["files"], dict) and m["files"]
              and isinstance(m["recipe"], dict) and isinstance(m["data"], (dict, type(None)))
              and _is_training(m.setdefault("training", None)))    # las de antes no lo llevan
        for name, f in m["files"].items() if ok else ():
            check_file_name(name)
            ok = ok and _SHA.match(f["sha256"]) and type(f["size"]) is int and f["size"] >= 0
    except (KeyError, TypeError, AttributeError) as e:
        raise StoreError("The description of the model is damaged.") from e
    if not ok:
        raise StoreError("The description of the model is damaged.")
    return m


class Store:
    def __init__(self, root=None):
        self.root = os.path.abspath(root or fs.default_root())
        self._lock = fs.FileLock(self._path("store.lock"))

    def _path(self, *parts):
        return os.path.join(self.root, *parts)

    def folder(self, name):
        path = self._path(name)
        os.makedirs(path, exist_ok=True)
        return path

    @contextmanager
    def staging(self):
        """Carpeta temporal en el mismo disco: mover un fichero de aquí al almacén no copia."""
        path = tempfile.mkdtemp(dir=self.folder("tmp"))
        try:
            yield path
        finally:
            shutil.rmtree(path, ignore_errors=True)

    # -- contenido ---------------------------------------------------------------------

    def object_path(self, sha256):
        if not _SHA.match(sha256):
            raise StoreError("The description of the model is damaged.")
        return self._path("objects", sha256[:2], sha256)

    def has(self, sha256, size=None):
        path = self.object_path(sha256)
        return os.path.isfile(path) and (size is None or os.path.getsize(path) == size)

    def _adopt(self, path, sha256, size):
        """Pone un fichero ya comprobado en su sitio. Hay que tener el cerrojo."""
        target = self.object_path(sha256)
        if not self.has(sha256, size):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
            if os.name == "nt" and os.path.exists(target):
                os.chmod(target, stat.S_IWRITE)
            os.replace(path, target)

    # -- versiones ---------------------------------------------------------------------

    def _manifest_path(self, version):
        if not isinstance(version, str) or not _ID.match(version):
            raise StoreError("There is no model version {}.", str(version)[:80])
        return self._path("versions", version + ".json")

    def get(self, version):
        """Manifiesto de una versión."""
        try:
            m = fs.read_json(self._manifest_path(version))
        except FileNotFoundError:
            raise StoreError("There is no model version {}.", version) from None
        except ValueError as e:
            raise StoreError("The description of the model is damaged.") from e
        return check_manifest(m)

    def scan(self):
        """``(manifiestos, dañados)``: uno que no se entiende no esconde a los demás."""
        good, bad = [], {}
        folder = self._path("versions")
        for file in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            if file.endswith(".json") and not file.startswith("."):
                try:
                    good.append(self.get(file[:-5]))
                except StoreError as e:
                    if os.path.exists(os.path.join(folder, file)):
                        bad[file[:-5]] = e
        good.sort(key=lambda m: (m["model"], m["number"]))
        return good, bad

    def versions(self, model=None, kind=None):
        return [m for m in self.scan()[0]
                if model in (None, m["model"]) and kind in (None, m["kind"])]

    def add(self, manifest, contents, version=None, should_stop=None):
        """Guarda una versión con sus ficheros ``{nombre: ruta}``, que se mueven al almacén.

        Un valor ``(sha256, size)`` en vez de una ruta es un fichero que ya está guardado.
        """
        listed = {}
        for name, source in contents.items():
            check_file_name(name)
            if isinstance(source, tuple):
                sha, size = source
            else:
                sha, size = fs.sha256_file(source, should_stop), os.path.getsize(source)
            listed[name] = {"sha256": sha, "size": size}
        with self._lock.held(should_stop):
            if version is not None and os.path.exists(self._manifest_path(version)):
                return self.get(version)          # otra ventana la ha guardado antes
            m = dict(copy.deepcopy(manifest), files=listed, schema=SCHEMA,
                     id=version or uuid.uuid4().hex, model=slug(manifest["name"]),
                     created=now(), updated=now())
            m["number"] = 1
            check_manifest(m)
            self._inherit(m)
            for name, source in contents.items():
                f = listed[name]
                if not isinstance(source, tuple):
                    self._adopt(source, f["sha256"], f["size"])
                elif not self.has(f["sha256"], f["size"]):
                    raise StoreError("The file {} of the model is missing. Download it again.",
                                     name)
            m["number"] = self._next_number(m["model"])
            self._write(m)
        return m

    def _inherit(self, m):
        """Una versión hereda las restricciones de aquello de lo que sale."""
        if m["state"] == ACTIVE and m["kind"] == OWN:
            raise StoreError("Validate this version before activating it.")
        for key in ("parent", "base"):
            if m[key] is None:
                continue
            above = self.get(m[key])
            if above["licence"]["restricted"] and not m["licence"]["restricted"]:
                m["licence"] = copy.deepcopy(above["licence"])
            m["forbids"] = sorted(set(m["forbids"]) | set(above["forbids"]))

    def _next_number(self, model):
        path = os.path.join(self.folder("models"), model + ".json")
        last = max([v["number"] for v in self.versions(model)], default=0)
        try:
            last = max(last, int(fs.read_json(path)["last"]))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        fs.write_json(path, {"last": last + 1})
        return last + 1

    def _write(self, m):
        self.folder("versions")
        fs.write_json(self._manifest_path(m["id"]), m)

    def _edit(self, version, change):
        with self._lock.held():
            m = self.get(version)
            fixed = {k: copy.deepcopy(m[k]) for k in _FIXED}
            change(m)
            m.update(fixed, updated=now())
            self._write(check_manifest(m))
            return m

    def annotate(self, version, notes):
        return self._edit(version, lambda m: m.update(notes=str(notes)))

    def add_metrics(self, version, report):
        """Añade una evaluación medida aquí: ``{task, metrics, reference, beats_reference, data…}``
        (``evaluations``)."""
        if not isinstance(report, dict) or not report.get("metrics") \
                or not report.get("reference") \
                or type(report.get("beats_reference")) is not bool:
            raise StoreError("An evaluation needs its metrics and those of its reference.")
        report = dict(report, id=uuid.uuid4().hex, date=now())
        report.pop("imported", None)
        return self._edit(version, lambda m: m["metrics"].append(report))

    def set_state(self, version, state):
        """Cambia el estado. Al activar una versión, la que estaba activa deja de estarlo."""
        if state not in STATES:
            raise ValueError(state)

        def change(m):
            if m["kind"] == BASE and state not in (ACTIVE, ARCHIVED):
                raise StoreError("A downloaded model can only be active or archived.")
            if m["kind"] == OWN and state in (VALIDATED, ACTIVE) \
                    and not evaluations.measured(m):
                raise StoreError(evaluations.why_not(m).key)
            m["state"] = state

        with self._lock.held():
            m = self._edit(version, change)
            if state == ACTIVE and m["kind"] == OWN:
                for other in self.versions(m["model"], OWN):
                    if other["id"] != version and other["state"] == ACTIVE:
                        self._edit(other["id"], lambda o: o.update(state=VALIDATED))
                        m = self._edit(version, lambda n, o=other: n.update(previous=o["id"]))
        return m

    def before(self, version):
        """La versión que estaba activa antes que esta y se puede volver a activar, o ``None``."""
        m, seen = self.get(version), set()
        if m["kind"] != OWN or m["state"] != ACTIVE:
            return None
        known = {v["id"]: v for v in self.versions(m["model"], OWN)}
        while m is not None and m.get("previous") not in seen:
            seen.add(m.get("previous"))
            m = known.get(m.get("previous"))
            if m is not None and m["id"] != version and m["state"] == VALIDATED \
                    and evaluations.measured(m):
                return m
        return None

    def go_back(self, version):
        """Vuelve a activar la que lo estaba antes de esta, que queda validada. Repetirlo sigue
        hacia atrás, sin alternar entre las dos últimas."""
        with self._lock.held():
            old = self.before(version)
            if old is None:
                raise StoreError("There is no earlier active version to go back to.")
            self._edit(version, lambda m: m.update(state=VALIDATED))
            return self._edit(old["id"], lambda m: m.update(state=ACTIVE))

    def children(self, version):
        """Versiones que necesitan los pesos de esta para funcionar."""
        return [m for m in self.scan()[0] if m["base"] == version]

    def why_kept(self, version):
        """Por qué no se puede borrar una versión (``StoreError``), o ``None``."""
        m = self.get(version)
        needed = self.children(version)
        if needed:
            return StoreError("{} needs this model: delete it first.",
                              "%s v%d" % (needed[0]["name"], needed[0]["number"]))
        waiting = Trainings(self.root).needs(version)
        if waiting:
            return StoreError("The training {} starts from this model and has not finished: finish it "
                              "or remove it first.", str(waiting[0].info.get("name"))[:200])
        if m["kind"] == OWN and m["state"] == ACTIVE:
            return StoreError("This version is active: before deleting it, activate another "
                              "one or archive it.")
        users = fs.Lease.users(self._path("leases")).get(version)
        if users:
            who = sorted(u for u in users if u)
            if who:
                return StoreError("This model is in use now in {}. Wait for it to finish, or stop "
                                  "it, and try again.", ", ".join(who))
            return StoreError("This model is in use now. Close what uses it and try again.")
        return None

    def delete(self, version, weights=False):
        """Borra una versión. Con ``weights``, también los ficheros que nadie más usa; si no, se
        van con ``clean``. Devuelve los bytes recuperados."""
        with self._lock.held():
            m, why = self.get(version), self.why_kept(version)
            if why is not None:
                raise why
            os.remove(self._manifest_path(version))
            seen.forget(self.root, version)
            good, bad = self.scan()
            if not weights or bad:            # sin entender todas, no se sabe qué pesos sobran
                return 0
            used = {f["sha256"] for v in good for f in v["files"].values()}
            return sum(_drop(self.object_path(sha)) for sha in
                       {f["sha256"] for f in m["files"].values()} - used if self.has(sha))

    # -- uso y limpieza ----------------------------------------------------------------

    def lease(self, version):
        """Avisa de que esta versión se está usando, hasta ``release()`` o hasta morir."""
        with self._lock.held():
            self.get(version)
            return fs.Lease(self._path("leases"), version)

    def spec(self, version):
        """Lo que necesita el proceso motor para cargar una versión, con su modelo base."""
        m = self.get(version)
        out = {"id": m["id"], "adapter": m["adapter"], "options": m["options"],
               "files": self._located(m), "delta": None}
        if m["base"]:
            base = self.get(m["base"])
            out.update(files=self._located(base), delta=out["files"],
                       options={**base["options"], **m["options"]})
        return out

    def _located(self, m):
        out = {}
        for name, f in m["files"].items():
            if not self.has(f["sha256"], f["size"]):
                raise StoreError("The file {} of the model is missing. Download it again.", name)
            out[name] = {"path": self.object_path(f["sha256"]), "sha256": f["sha256"]}
        return out

    def verify(self, version, should_stop=None):
        """Nombres de los ficheros de una versión que faltan o han cambiado.

        Lo dañado se quita, para que volver a descargarlo lo reponga.
        """
        wrong = []
        for name, f in self.get(version)["files"].items():
            path = self.object_path(f["sha256"])
            if os.path.isfile(path) and fs.sha256_file(path, should_stop) == f["sha256"]:
                continue
            wrong.append(name)
            if os.path.isfile(path):
                with self._lock.held(should_stop):
                    _drop(path)
        return wrong

    def restore(self, version, name, path):
        """Repone un fichero que faltaba, si es exactamente el que era."""
        f = self.get(version)["files"][name]
        if fs.sha256_file(path) != f["sha256"]:
            raise StoreError("The downloaded file does not match its checksum.")
        with self._lock.held():
            self._adopt(path, f["sha256"], f["size"])

    def _objects(self):
        for folder, _, names in os.walk(self._path("objects")):
            for name in names:
                if _SHA.match(name):
                    yield name, os.path.join(folder, name)

    def leftovers(self):
        """Lo que se puede limpiar: ``{"weights": bytes, "downloads": bytes, "busy": bytes}``.

        ``weights`` son ficheros que ninguna versión usa (``None`` si alguna no se entiende y no se
        puede saber). ``downloads``, descargas a medias que nadie está siguiendo ahora; ``busy``,
        las que sí.
        """
        good, bad = self.scan()
        used = {f["sha256"] for m in good for f in m["files"].values()}
        out = {"weights": None if bad else sum(
            os.path.getsize(path) for sha, path in self._objects() if sha not in used),
            "downloads": 0, "busy": 0}
        for path, busy in self._loose():
            out["busy" if busy else "downloads"] += _bytes(path)
        return out

    def _loose(self):
        """``(ruta, si se puede estar usando ahora)`` de lo que hay en ``downloads`` y ``tmp``."""
        locks = [self._path("downloads", n) for n in _names(self._path("downloads"))]
        locks += [self._path("engine", n) for n in _names(self._path("engine"))]
        # mientras alguien descarga, lo que ya tiene entero espera ahí sin cerrojo
        working = any(p.endswith(".lock") and fs.is_locked(p) for p in locks)
        for folder, recent in (("downloads", 60), ("tmp", 86400)):
            for name in _names(self._path(folder)):
                path = self._path(folder, name)
                yield path, (working and folder == "downloads"
                             or time.time() - _newest(path) < recent)

    def clean(self, downloads_older_than=30 * 86400, weights=True):
        """Borra el contenido que ninguna versión usa y las descargas a medias que lleven paradas
        esos segundos (``None``: ninguna). Devuelve los bytes recuperados.

        Si algún manifiesto no se entiende (dañado, o de una versión más nueva del add-on), no
        se sabe qué pesos usa, así que no se borra ninguno.
        """
        freed = 0
        with self._lock.held():
            if weights:
                good, bad = self.scan()
                if bad:
                    raise StoreError("Nothing was cleaned: the description of {} cannot be read.",
                                     sorted(bad)[0])
                used = {f["sha256"] for m in good for f in m["files"].values()}
                for sha, path in list(self._objects()):
                    if sha not in used:
                        freed += _drop(path)
            if downloads_older_than is not None:
                old = time.time() - downloads_older_than
                for path, busy in list(self._loose()):
                    if not busy and _newest(path) <= old:
                        freed += _drop(path)
        return freed

    def usage(self):
        """Bytes por versión: ``own``, lo que se recuperaría al borrarla; ``total``, lo que usa."""
        good = self.scan()[0]
        owners = {}
        for m in good:
            for f in m["files"].values():
                owners.setdefault(f["sha256"], set()).add(m["id"])
        size = lambda m, only: sum(
            {f["sha256"]: f["size"] for f in m["files"].values()
             if not only or len(owners[f["sha256"]]) == 1}.values())
        return {m["id"]: {"own": size(m, True), "total": size(m, False)} for m in good}

    # -- condiciones de uso --------------------------------------------------------------

    def _acceptance(self, licence):
        key = "%s--%s--%s" % (slug(licence["subject"]), slug(licence["id"]),
                              str(licence.get("text_id") or "")[:12])
        return os.path.join(self.folder("accepted"), key + ".json")

    def is_accepted(self, licence):
        """Si el usuario aceptó estas condiciones (este mismo texto) para este modelo."""
        return not licence["restricted"] or os.path.exists(self._acceptance(licence))

    def accept(self, licence):
        """Apunta que el usuario acepta las condiciones. Solo debe llamarlo su clic."""
        fs.write_json(self._acceptance(licence), {"licence": licence, "date": now()})

    def require_accepted(self, licence):
        if not self.is_accepted(licence):
            raise LicenceError(licence)


def _names(folder):
    return sorted(os.listdir(folder)) if os.path.isdir(folder) else []


def _bytes(path):
    """Lo que ocupa un fichero o una carpeta. Puede desaparecer mientras se mira."""
    if not os.path.isdir(path):
        try:
            return os.path.getsize(path)
        except OSError:
            return 0
    return sum(_bytes(os.path.join(d, f)) for d, _, names in os.walk(path) for f in names)


def _newest(path):
    """Cuándo se escribió por última vez en un fichero, o en cualquiera de una carpeta."""
    found = [path] + [os.path.join(d, f) for d, _, names in os.walk(path) for f in names]
    return max([os.path.getmtime(p) for p in found if os.path.exists(p)], default=0)


def _drop(path):
    size = _bytes(path)
    try:
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            if os.name == "nt":
                os.chmod(path, stat.S_IWRITE)
            os.remove(path)
    except OSError:                # en Windows, un fichero abierto no se puede borrar
        return 0
    return size
