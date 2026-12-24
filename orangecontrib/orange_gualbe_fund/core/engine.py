# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""El motor: PyTorch y las bibliotecas de los modelos, en una carpeta propia.

    engine/cp312-macos-arm64/base-<bloqueo>/site/…      paquetes
    engine/cp312-macos-arm64/base-<bloqueo>/engine.json lo último que se escribe

No toca ni las apps de Orange ni ``~/Library/Python``, ni usa pip. Las ruedas están fijadas en
``engine.lock.json`` con su huella. Se preparan en una carpeta temporal, se prueban allí y se
ponen en su sitio con un cambio de nombre: una instalación a medias nunca parece buena.
"""
import hashlib
import json
import os
import platform
import shutil
import stat
import sys
import tempfile
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from ..i18n import LocalizedError
from . import files as fs
from .cancel import check
from .http import Http

LOCK_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine.lock.json")
MARK = "engine.json"
MISSING, READY, DAMAGED, OUTDATED, UNSUPPORTED = (
    "missing", "ready", "damaged", "outdated", "unsupported")
DOWNLOADING, INSTALLING, CHECKING = (
    "Downloading the engine…", "Installing the engine…", "Checking the engine…")


class EngineError(LocalizedError):
    """El motor no se puede instalar o usar (el mensaje dice por qué)."""


@dataclass(frozen=True)
class Plan:
    """Lo que costaría instalar: se enseña antes de empezar."""
    packages: int
    download: int                  # bytes por bajar
    installed: int                 # bytes que ocupará
    free: int                      # bytes libres en el disco

    @property
    def fits(self):
        return self.free > 1.1 * (self.download + self.installed)


def target_key(version=None, system=None, machine=None):
    version = version or sys.version_info[:2]
    system = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}.get(
        system or platform.system(), "other")
    machine = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}.get(
        (machine or platform.machine()).lower(), "other")
    return "cp%d%d-%s-%s" % (version[0], version[1], system, machine)


class Engine:
    def __init__(self, root, lock=LOCK_FILE, key=None):
        self.root = os.path.abspath(root)
        with open(lock, encoding="utf-8") as f:
            self.lock = json.load(f)
        self.key = key or target_key()
        self.folder = os.path.join(self.root, "engine", self.key)
        self._guard = fs.FileLock(self.folder + ".lock")

    # -- qué hay -----------------------------------------------------------------------

    @property
    def problem(self):
        """Por qué no hay motor para este ordenador, o ``None``."""
        if self.key not in self.lock["targets"]:
            return EngineError("There is no engine yet for this system and version of Python "
                               "({}).", self.key)
        minimum = self.lock["minimum"].get(self.key.split("-", 1)[1])
        if minimum and sys.platform == "darwin":
            here = [int(n) for n in platform.mac_ver()[0].split(".")[:2] if n.isdigit()]
            if here < minimum:
                return EngineError("The engine needs macOS {} or later.", minimum[0])
        return None

    @property
    def parts(self):
        """``base`` y los añadidos que se instalan aparte (``tabpfn``)."""
        return tuple(self.lock["targets"].get(self.key, ()))

    def _wheels(self, part):
        return self.lock["targets"][self.key][part]

    def _id(self, part):
        target = self.lock["targets"][self.key]
        names = [target["base"], target[part]]
        shas = [[self.lock["files"][n]["sha256"] for n in group] for group in names]
        return hashlib.sha256(json.dumps(shas).encode()).hexdigest()[:12]

    def path(self, part="base"):
        return os.path.join(self.folder, "%s-%s" % (part, self._id(part)))

    def _mark(self, part):
        try:
            mark = fs.read_json(os.path.join(self.path(part), MARK))
            return mark if mark["id"] == self._id(part) else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def status(self, part="base"):
        if self.problem:
            return UNSUPPORTED
        if self._mark(part):
            return READY
        if os.path.isdir(self.path(part)):
            return DAMAGED
        return OUTDATED if self._others(part) else MISSING

    def _others(self, part):
        here = os.path.basename(self.path(part))
        return [os.path.join(self.folder, n) for n in
                (os.listdir(self.folder) if os.path.isdir(self.folder) else [])
                if n.startswith(part + "-") and n != here]

    def versions(self):
        """``{paquete: versión}`` de lo que fija el bloqueo para este Python."""
        return {f["name"]: f["version"] for part in self.parts
                for f in map(self.lock["files"].get, self._wheels(part))}

    def site_paths(self):
        """Carpetas de paquetes para el proceso motor. Falla si el motor no está listo."""
        if self.problem:
            raise self.problem
        state = self.status()
        if state != READY:
            raise EngineError("The engine is damaged: repair it." if state == DAMAGED
                              else "The engine is not installed.")
        return [os.path.join(self.path(p), "site") for p in self.parts
                if self.status(p) == READY]

    def size_on_disk(self):
        """Bytes que ocupan todos los motores, por carpeta de Python."""
        base = os.path.dirname(self.folder)
        return {k: sum(os.path.getsize(os.path.join(d, f))
                       for d, _, names in os.walk(os.path.join(base, k)) for f in names)
                for k in (sorted(os.listdir(base)) if os.path.isdir(base) else [])
                if os.path.isdir(os.path.join(base, k))}

    # -- instalar ----------------------------------------------------------------------

    def _download_path(self, wheel):
        return os.path.join(self.root, "downloads", self.lock["files"][wheel]["sha256"] + ".whl")

    def plan(self, part="base"):
        if self.problem:
            raise self.problem
        rows = [(w, self.lock["files"][w]) for w in self._wheels(part)]
        return Plan(len(rows),
                    sum(f["size"] for w, f in rows
                        if not os.path.exists(self._download_path(w))),
                    sum(f["installed"] for _, f in rows), fs.free_space(self.root))

    def install(self, part="base", http=None, progress=None, should_stop=None):
        """Instala una parte. ``progress(etapa, hecho, total)``, en bytes.

        Al parar o fallar no queda nada instalado; las ruedas ya bajadas sirven para la próxima.
        """
        plan = self.plan(part)
        with self._guard.held(should_stop, timeout=3600):
            if self.status(part) == READY:
                return
            if part != "base" and self.status() != READY:
                raise EngineError("The engine is not installed.")
            if not plan.fits:
                raise EngineError("There is not enough free space: {} MB are needed.",
                                  int(1.1 * (plan.download + plan.installed)) >> 20)
            os.makedirs(self.folder, exist_ok=True)
            self._sweep()
            wheels = self._wheels(part)
            self._fetch(wheels, http or Http(), progress, should_stop)
            staging = tempfile.mkdtemp(dir=self.folder, prefix=".tmp-")
            try:
                contents = self._unpack(wheels, os.path.join(staging, "site"), progress,
                                        should_stop)
                _say(progress, CHECKING, 0, 1)
                extra = [] if part == "base" else [os.path.join(self.path(), "site")]
                facts = self._probe(extra + [os.path.join(staging, "site")], part, should_stop)
                fs.write_json(os.path.join(staging, MARK), {
                    "format": 1, "id": self._id(part), "part": part, "facts": facts,
                    "files": contents})
                check(should_stop)
                if os.path.isdir(self.path(part)):           # una dañada
                    _discard(self.path(part))
                os.rename(staging, self.path(part))
            finally:
                shutil.rmtree(staging, ignore_errors=True)
            self._forget(wheels)
            if self._key_in_use() is False:
                for old in self._others(part):
                    _discard(old)
            _say(progress, CHECKING, 1, 1)

    def _fetch(self, wheels, http, progress, should_stop):
        total, done = sum(self.lock["files"][w]["size"] for w in wheels), 0
        for w in wheels:
            f = self.lock["files"][w]
            http.download(f["url"], self._download_path(w), f["size"], f["sha256"],
                          lambda n, base=done: _say(progress, DOWNLOADING, base + n, total),
                          should_stop)
            done += f["size"]
            _say(progress, DOWNLOADING, done, total)

    def _forget(self, wheels):
        for w in wheels:
            for path in (self._download_path(w), self._download_path(w) + ".lock"):
                if os.path.exists(path):
                    os.remove(path)

    def _unpack(self, wheels, site, progress, should_stop):
        """Desempaqueta varias ruedas. Devuelve ``{rueda: {fichero: [tamaño, crc]}}``."""
        total, done = sum(self.lock["files"][w]["installed"] for w in wheels), [0]
        broken = []

        def work(wheel):
            def step(n):
                if broken:                       # otra rueda ha fallado o se ha parado
                    raise broken[0]
                check(should_stop)
                done[0] += n
                _say(progress, INSTALLING, min(done[0], total), total)
            try:
                return unpack_wheel(self._download_path(wheel), site, step)
            except BaseException as e:
                broken.append(e)
                raise
        os.makedirs(site, exist_ok=True)
        with ThreadPoolExecutor(4) as threads:
            return dict(zip(wheels, threads.map(work, wheels)))

    def _probe(self, paths, part, should_stop):
        """Carga las bibliotecas de verdad, en un proceso aparte, y devuelve qué ha visto."""
        from .client import Client, WorkerError
        with Client(self, paths=paths) as client:
            try:
                return client.request("probe", {"part": part}, should_stop=should_stop).data
            except WorkerError as e:
                raise EngineError("The engine does not work on this computer: {}",
                                  e.cause) from e

    def _sweep(self):
        """Quita lo que dejó a medias un proceso que murió. Hay que tener el cerrojo."""
        for name in os.listdir(self.folder):
            if name.startswith("."):
                shutil.rmtree(os.path.join(self.folder, name), ignore_errors=True)

    # -- comprobar, reparar y borrar -----------------------------------------------------

    def check(self, part="base", progress=None, should_stop=None):
        """Ruedas con algún fichero que falta o ha cambiado (lista vacía: todo bien)."""
        mark = self._mark(part)
        if mark is None:
            return list(self._wheels(part)) if os.path.isdir(self.path(part)) else []
        return self._damaged(part, mark["files"], progress, should_stop)

    def _damaged(self, part, contents, progress=None, should_stop=None):
        site, wrong, done = os.path.join(self.path(part), "site"), [], 0
        total = sum(size for files in contents.values() for size, _ in files.values())
        for wheel, files in contents.items():
            for name, (size, crc) in files.items():
                check(should_stop)
                if _crc(os.path.join(site, name), size) != crc:
                    wrong.append(wheel)
                    break
                done += size
                _say(progress, CHECKING, done, total)
        return wrong

    def repair(self, part="base", http=None, progress=None, should_stop=None):
        """Repone las ruedas dañadas y devuelve cuáles eran."""
        if self.status(part) != DAMAGED:
            wrong = self.check(part, progress, should_stop)
            if not wrong:
                return []
        with self._guard.held(should_stop, timeout=3600):
            mark = self._mark(part)
            if mark is None:                    # se quedó a medias: de cero
                wheels = list(self._wheels(part))
                if os.path.isdir(self.path(part)):
                    _discard(self.path(part))
                self.install(part, http, progress, should_stop)
                return wheels
            wrong = self._damaged(part, mark["files"], None, should_stop)
            self._sweep()
            self._fetch(wrong, http or Http(), progress, should_stop)
            staging = tempfile.mkdtemp(dir=self.folder, prefix=".tmp-")
            try:
                fresh = self._unpack(wrong, os.path.join(staging, "site"), progress,
                                     should_stop)
                # desde aquí y hasta el final, el motor no vale
                os.remove(os.path.join(self.path(part), MARK))
                site = os.path.join(self.path(part), "site")
                for files in fresh.values():
                    for name in files:
                        target = os.path.join(site, name)
                        os.makedirs(os.path.dirname(target), exist_ok=True)
                        os.replace(os.path.join(staging, "site", name), target)
                mark["files"].update(fresh)
                if self._damaged(part, mark["files"], progress, should_stop):
                    raise EngineError("The engine could not be repaired: delete it and install "
                                      "it again.")
                fs.write_json(os.path.join(self.path(part), MARK), mark)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
            self._forget(wrong)
            return wrong

    def lease(self):
        """Avisa de que un proceso está usando el motor de este Python."""
        with self._guard.held():
            return fs.Lease(os.path.join(self.root, "leases"), "engine-" + self.key)

    def _key_in_use(self):
        return "engine-" + self.key in fs.Lease.alive(os.path.join(self.root, "leases"))

    def remove(self, part=None):
        """Borra el motor de este Python (o solo un añadido). Los modelos se quedan."""
        with self._guard.held(timeout=5):
            if self._key_in_use():
                raise EngineError("The engine is in use now. Close what uses it and try again.")
            if not os.path.isdir(self.folder):
                return
            self._sweep()
            for name in os.listdir(self.folder):
                if part in (None, "base", name.rsplit("-", 1)[0]):   # sin base no hay añadidos
                    _discard(os.path.join(self.folder, name))
            if not os.listdir(self.folder):
                os.rmdir(self.folder)


def _say(progress, stage, done, total):
    if progress is not None:
        progress(stage, done, total)


def _crc(path, size):
    """CRC de un fichero, o ``None`` si falta o no mide lo que debe."""
    try:
        if os.path.getsize(path) != size:
            return None
        value = 0
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                value = zlib.crc32(block, value)
        return value
    except OSError:
        return None


def _discard(path):
    """Borra una carpeta de modo que, si algo falla a medias, no parezca entera."""
    trash = os.path.join(os.path.dirname(path), ".old-" + os.path.basename(path))
    shutil.rmtree(trash, ignore_errors=True)
    try:
        os.rename(path, trash)
    except OSError as e:                       # en Windows, con un fichero abierto
        raise EngineError("The engine is in use now. Close what uses it and try "
                          "again.") from e
    shutil.rmtree(trash, ignore_errors=True)


def unpack_wheel(path, site, step=lambda n: None):
    """Desempaqueta una rueda ya verificada en ``site``: ``{fichero: [tamaño, crc]}``.

    Los programas y ficheros sueltos (``*.data/scripts``, ``data``, ``headers``) no hacen falta.
    """
    out = {}
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            parts = info.filename.split("/")
            if parts[0].endswith(".data"):
                if len(parts) < 3 or parts[1] not in ("purelib", "platlib"):
                    continue
                parts = parts[2:]
            name = "/".join(parts)
            if info.is_dir():
                continue
            if not name or os.path.isabs(name) or "\\" in name or ":" in name \
                    or any(p in ("", ".", "..") for p in parts):
                raise EngineError("The package {} is not valid.", os.path.basename(path))
            target = os.path.join(site, *parts)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(info) as source, open(target, "wb") as f:
                for block in iter(lambda: source.read(1 << 20), b""):
                    f.write(block)
                    step(len(block))
            mode = info.external_attr >> 16
            if mode & stat.S_IXUSR and os.name != "nt":
                os.chmod(target, 0o755)
            out[name] = [info.file_size, info.CRC]
    return out
