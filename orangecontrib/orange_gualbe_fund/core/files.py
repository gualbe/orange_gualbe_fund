# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Ficheros: carpeta de datos, escritura atómica, huellas y cerrojos entre procesos."""
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from contextlib import contextmanager

from ..i18n import LocalizedError
from .cancel import check

BLOCK = 1 << 20


class BusyError(LocalizedError):
    """Otro proceso tiene ocupado lo que hace falta."""


def default_root():
    """Carpeta común a todas las instalaciones de Orange del usuario.

    No sale de ``environ.data_dir()``: el fork y el Orange oficial usan carpetas distintas,
    y aquí los modelos y las versiones se comparten.
    """
    home = os.path.expanduser("~")
    if sys.platform == "darwin":
        base = os.path.join(home, "Library", "Application Support")
    elif os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share")
    return os.path.join(base, "orange_gualbe_fund")


def write_atomic(path, data):
    """Escribe y sincroniza en un temporal, y lo pone en su sitio de un golpe."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def to_json(value):
    """Como se guarda. ``ValueError`` si lleva NaN, infinitos o texto que no es UTF-8."""
    return json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False).encode("utf-8")


def write_json(path, value):
    write_atomic(path, to_json(value))


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path, should_stop=None, digest=None):
    """SHA-256 de un fichero (o el resultado de seguir con ``digest``)."""
    digest = hashlib.sha256() if digest is None else digest
    with open(path, "rb") as f:
        while True:
            check(should_stop)
            block = f.read(BLOCK)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def fingerprint(*arrays):
    """Huella de unos datos: identifica con qué se entrenó sin guardar nada de ellos."""
    import numpy as np
    digest = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        if a.dtype.kind in "OUS":
            a = np.frombuffer(json.dumps([str(v) for v in a.ravel()]).encode(), dtype="u1")
        digest.update(("%s%s;" % (a.dtype.str, a.shape)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def free_space(path):
    """Bytes libres en el disco de ``path``, que puede no existir todavía."""
    import shutil
    while not os.path.isdir(path):
        path = os.path.dirname(path)
    return shutil.disk_usage(path).free


# -- cerrojos --------------------------------------------------------------------------
# El sistema los suelta solo si el proceso muere, así que nunca queda uno olvidado.

def _try_lock(f):
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


class FileLock:
    """Cerrojo entre procesos y entre hilos. El mismo hilo puede volver a cogerlo."""

    def __init__(self, path):
        self.path = path
        self._mine = threading.local()

    @contextmanager
    def held(self, should_stop=None, timeout=60):
        if getattr(self._mine, "depth", 0):
            self._mine.depth += 1
            try:
                yield
            finally:
                self._mine.depth -= 1
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a+b") as f:
            end = time.monotonic() + timeout
            while not _try_lock(f):
                check(should_stop)
                if time.monotonic() > end:
                    raise BusyError("Another Orange window is using the models folder. Try "
                                    "again in a moment.")
                time.sleep(.02)
            self._mine.depth = 1
            try:
                yield                      # al cerrar el fichero se suelta
            finally:
                self._mine.depth = 0


def is_locked(path):
    """Si alguien tiene ahora ese cerrojo. No lo crea."""
    try:
        with open(path, "r+b") as f:
            return not _try_lock(f)
    except OSError:
        return False


def application():
    """Cómo se llama el programa en marcha para el usuario: «Orange», «Orange-Gualbe» o ""."""
    parts = os.path.abspath(sys.executable).split(os.sep)
    return next((p[:-4] for p in parts if p.endswith(".app") and p != "Python.app"), "")[:60]


class Lease:
    """Aviso de «esto se está usando» que desaparece con el proceso que lo puso."""

    def __init__(self, folder, name):
        os.makedirs(folder, exist_ok=True)
        fd, self.path = tempfile.mkstemp(dir=folder, prefix=name + ".")
        self._file = os.fdopen(fd, "r+b")
        _try_lock(self._file)
        # el primer byte es el del cerrojo: en Windows no se puede leer mientras está puesto
        self._file.write(b" " + application().encode("utf-8"))
        self._file.flush()

    def release(self):
        if self._file is not None:
            self._file.close()
            self._file = None
            _remove(self.path)

    @staticmethod
    def alive(folder):
        """Nombres con algún aviso vivo. Borra los de procesos que ya no están."""
        return set(Lease.users(folder))

    @staticmethod
    def users(folder):
        """``{nombre: programas que lo usan ahora}``; "" es uno que no se sabe cuál es."""
        names = {}
        for file in os.listdir(folder) if os.path.isdir(folder) else []:
            path = os.path.join(folder, file)
            try:
                with open(path, "r+b") as f:
                    if not _try_lock(f):
                        f.seek(1)
                        who = f.read(100).decode("utf-8", "replace")
                        names.setdefault(file.rsplit(".", 1)[0], set()).add(who)
                        continue
            except OSError:
                continue
            _remove(path)
        return names


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass
