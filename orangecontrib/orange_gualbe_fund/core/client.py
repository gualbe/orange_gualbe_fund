# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""El lado de Orange del proceso motor: lo lanza, le habla y lo cierra.

Cada petición lleva todo lo que hace falta para contestarla (qué modelo y qué datos), y el
proceso guarda en memoria lo que ya ha cargado. Así, si muere, la siguiente petición lanza otro
y sale bien sin que nadie tenga que rehacer nada.
"""
import atexit
import itertools
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field

from ..i18n import LocalizedError, LocalizedMessage
from . import protocol
from .cancel import Cancelled, check
from .process import python_executable, spawn

IDLE = 600                    # segundos sin uso hasta cerrarlo
GRACE = 5                     # lo que se espera a que pare por las buenas
START = 120                   # lo que puede tardar en arrancar
LOGS = 10
# Del entorno de Orange solo pasa lo que el sistema necesita: ni claves ni rutas de Python
_ENVIRONMENT = ("HOME", "USER", "LOGNAME", "PATH", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL",
                "LC_CTYPE", "SYSTEMROOT", "WINDIR", "USERPROFILE", "LOCALAPPDATA", "APPDATA",
                "PROGRAMDATA", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
                "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS")


class WorkerError(LocalizedError):
    """La petición ha fallado en el proceso motor. ``cause`` es el error original."""

    def __init__(self, key, *fmt, cause=""):
        super().__init__(key, *fmt)
        self.cause = cause or str(self)


class WorkerDied(WorkerError):
    """El proceso motor se ha cerrado a mitad de una petición."""


@dataclass(frozen=True)
class Answer:
    data: dict
    arrays: dict = field(repr=False, default_factory=dict)
    device: str = None
    seconds: float = 0.0
    warnings: tuple = ()                    # LocalizedMessage
    loading: float = 0.0                    # de ``seconds``, lo que tardó en cargar el modelo


class Client:
    """Un proceso motor, que se lanza con la primera petición. Vale desde varios hilos."""

    def __init__(self, engine, paths=None, gpu_memory_gb=None, idle=IDLE, network=False,
                 gentle=False):
        self.engine, self._paths = engine, paths
        self.gpu_memory_gb, self.idle, self.network = gpu_memory_gb, idle, network
        self.gentle = gentle                        # con menos prioridad que los demás programas
        self._lock = threading.Lock()               # una petición cada vez
        self._process = self._answers = self._timer = self._lease = self._tmp = None
        self._ids = itertools.count(1)
        self.log = None
        _alive.add(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def pid(self):
        """Identificador del proceso, o ``None`` si no hay ninguno en marcha."""
        p = self._process
        return p.pid if p is not None and p.poll() is None else None

    # -- peticiones ----------------------------------------------------------------------

    def another(self, gpu_memory_gb):
        """Otro proceso motor, aparte y con menos prioridad: para entrenar sin estorbar."""
        return Client(self.engine, self._paths, gpu_memory_gb, self.idle, gentle=True)

    def request(self, op, params=None, arrays=None, progress=None, should_stop=None,
                on_event=None, grace=None):
        """Pide algo y espera la respuesta. ``progress(etapa, hecho, total)``. ``on_event(datos)``:
        lo que cuenta un entrenamiento. ``grace``: segundos para que pare por las buenas."""
        while not self._lock.acquire(timeout=.1):
            check(should_stop)
        try:
            check(should_stop)
            self._cancel_timer()
            if self.pid is None:
                self._start(should_stop)
            number = next(self._ids)
            self._send({"type": "request", "id": number, "op": op, "params": params or {}},
                       arrays, should_stop)
            return self._wait(number, progress, should_stop, on_event, grace)
        except BaseException as e:
            if self.pid is None:
                self._reap()
            elif not isinstance(e, (WorkerError, Cancelled)):
                self._kill()          # ha fallado este lado: que no siga calculando para nadie
                self._reap()
            raise
        finally:
            self._start_timer()
            self._lock.release()

    def convert(self, kind, path, folder, name, should_stop=None):
        """Convierte un ``.ckpt`` en safetensors. Devuelve ``{nombre: ruta}``."""
        return self.request("convert", {"kind": kind, "path": path, "folder": folder,
                                        "name": name}, should_stop=should_stop).data["files"]

    def _send(self, message, arrays, should_stop):
        """Escribe en otro hilo: con matrices grandes, la tubería se llena si el proceso no lee."""
        process, failure = self._process, []

        def work():
            try:
                protocol.write(process.stdin, message, arrays)
            except (OSError, ValueError) as e:
                if not isinstance(e, OSError) and process.poll() is None:
                    failure.append(e)
        if not arrays:
            work()
        else:
            thread = threading.Thread(target=work, daemon=True, name="fund-send")
            thread.start()
            while thread.is_alive():
                thread.join(.1)
                if thread.is_alive() and should_stop is not None and should_stop():
                    self._kill()                    # a medio mensaje no hay otra forma
                    raise Cancelled()
        if failure:
            raise failure[0]

    def _wait(self, number, progress, should_stop, on_event=None, grace=None):
        asked = None
        while True:
            if asked is None and should_stop is not None and should_stop():
                asked = time.monotonic()
                try:
                    protocol.write(self._process.stdin, {"type": "cancel", "id": number})
                except OSError:
                    pass
            if asked is not None and time.monotonic() - asked > (grace or GRACE):
                self._kill()
                raise Cancelled()
            try:
                message, arrays = self._answers.get(timeout=.05)
            except queue.Empty:
                continue
            kind = message["type"]
            if kind == "gone":
                if asked is not None:
                    raise Cancelled()
                raise self._died()
            if message["id"] != number:
                continue
            if kind == "progress":
                if progress is not None and asked is None:
                    progress(message["stage"], message["done"], message["total"])
            elif kind == "event":
                if on_event is not None:
                    on_event(message["event"])
            elif kind == "cancelled":
                raise Cancelled()
            elif kind == "error":
                if message["key"] is None:
                    raise WorkerError("The model failed: {}", message["cause"],
                                      cause=message["cause"])
                raise WorkerError(message["key"], *map(_rich, message["fmt"]))
            else:
                return Answer(message["data"], arrays, message["device"], message["seconds"],
                              tuple(LocalizedMessage(k, *f) for k, f in message["warnings"]),
                              message.get("loading", 0.))

    # -- vida del proceso ----------------------------------------------------------------

    def _start(self, should_stop):
        self._reap()
        paths = self._paths or self.engine.site_paths()
        root = self.engine.root
        logs = os.path.join(root, "logs")
        os.makedirs(logs, exist_ok=True)
        _trim(logs)
        if self._paths is None:
            self._lease = self.engine.lease()
        name = "worker-%s-%s" % (time.strftime("%Y%m%d-%H%M%S"), uuid.uuid4().hex[:6])
        self.log = os.path.join(logs, name + ".log")
        self._tmp = os.path.join(root, "tmp", name)
        os.makedirs(self._tmp)
        config = {"paths": paths, "tmp": self._tmp, "gpu_memory_gb": self.gpu_memory_gb,
                  "network": self.network, "gentle": self.gentle}
        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
        env = {k: os.environ[k] for k in _ENVIRONMENT if k in os.environ}
        env.update(HF_HUB_OFFLINE="0" if self.network else "1", TRANSFORMERS_OFFLINE="1",
                   HF_HOME=os.path.join(self._tmp, "hf"), HF_HUB_DISABLE_TELEMETRY="1",
                   DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false",
                   # las bibliotecas recorren conjuntos de textos, y Python cambia su orden en cada
                   # proceso: sin esto, repetir o reanudar un entrenamiento no da lo mismo
                   PYTHONHASHSEED="0",
                   MPLCONFIGDIR=os.path.join(self._tmp, "mpl"))
        if self.network:                # el Python de las apps no sabe dónde están las autoridades
            env.update({"SSL_CERT_FILE": c for c in (
                os.path.join(p, "certifi", "cacert.pem") for p in paths) if os.path.exists(c)})
        if sys.platform == "darwin":
            # XGBoost no trae OpenMP en Mac: que use el de PyTorch, y así solo hay uno
            env["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(
                [os.path.join(p, "torch", "lib") for p in paths] + ["/usr/lib"])
        with open(self.log, "wb") as log:
            self._process = spawn(
                [python_executable(), "-P", "-s", "-S", "-X", "utf8", worker, json.dumps(config)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
        self._answers = queue.SimpleQueue()
        threading.Thread(target=_listen, args=(self._process.stdout, self._answers),
                         daemon=True, name="fund-listen").start()
        end = time.monotonic() + START
        while True:
            try:
                message, _ = self._answers.get(timeout=.1)
                break
            except queue.Empty:
                if (should_stop is not None and should_stop()) or time.monotonic() > end:
                    self._kill()
                    check(should_stop)
                    raise WorkerDied("The engine does not start.") from None
        if message["type"] == "gone":
            raise self._died()
        if message.get("protocol") != protocol.VERSION:
            self._kill()
            raise WorkerDied("The engine does not start.")

    def _died(self):
        """El error de un proceso que se ha cerrado solo, con lo que se sepa de la causa."""
        try:
            code = self._process.wait(2)
        except subprocess.TimeoutExpired:           # la tubería se ha roto, pero sigue vivo
            self._kill()
            code = None
        cause = self._last_words()
        if code is not None and code < 0:
            try:
                cause = signal.Signals(-code).name
            except ValueError:
                cause = "signal %d" % -code
        else:
            cause = "exit code %s%s" % (code, ": " + cause if cause else "")
        return WorkerDied("The engine closed unexpectedly ({}). Try again: it starts by itself.",
                          cause, cause=cause)

    def _last_words(self):
        try:
            with open(self.log, "rb") as f:
                f.seek(max(0, os.path.getsize(self.log) - 4000))
                lines = f.read().decode("utf-8", "replace").strip().splitlines()
            return lines[-1].strip()[:300] if lines else ""
        except OSError:
            return ""

    def _kill(self):
        p = self._process
        if p is not None and p.poll() is None:
            p.kill()
            p.wait()

    def _reap(self):
        """Limpia lo que queda de un proceso que ya no está."""
        p, self._process = self._process, None
        if p is not None:
            for stream in (p.stdin, p.stdout):
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        if self._tmp:
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = None
        if self._lease is not None:
            self._lease.release()
            self._lease = None

    def _stop(self):
        """Cierra el proceso. Hay que tener ``_lock``, o que ya no importe."""
        p = self._process
        if p is not None and p.poll() is None:
            try:
                p.stdin.close()                     # la señal de que ha acabado
                p.wait(3)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self._kill()
        self._reap()

    def close(self, wait=True):
        """Cierra el proceso. Con ``wait=False`` corta lo que esté haciendo."""
        self._cancel_timer()
        if not wait:
            self._kill()
        with self._lock:
            self._cancel_timer()
            self._stop()

    def _start_timer(self):
        if self.idle and self.pid is not None:
            self._timer = threading.Timer(self.idle, self._expire)
            self._timer.daemon = True
            self._timer.start()

    def _cancel_timer(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _expire(self):
        if self._lock.acquire(blocking=False):      # si está ocupado, no está sin uso
            try:
                self._stop()
            finally:
                self._lock.release()


def _rich(value):
    """El argumento de un mensaje como salió del proceso: un texto, u otro mensaje."""
    if isinstance(value, dict):
        return LocalizedMessage(value["key"], *map(_rich, value["fmt"]))
    return value


def _listen(stream, answers):
    try:
        while True:
            answers.put(protocol.read(stream))
    except (EOFError, OSError, ValueError, protocol.ProtocolError):
        answers.put(({"type": "gone"}, {}))


def _trim(folder):
    """Se guardan solo los últimos registros."""
    names = sorted(n for n in os.listdir(folder) if n.startswith("worker-"))
    for n in names[:-LOGS]:
        try:
            os.remove(os.path.join(folder, n))
        except OSError:
            pass


_alive = weakref.WeakSet()


@atexit.register
def _close_all():
    for client in list(_alive):
        client._kill()                              # pylint: disable=protected-access
        client._reap()                              # pylint: disable=protected-access
