# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Red: solo https, solo servidores conocidos y con límites (adaptado de orange_gualbe_green).

Nada se pide sin que el usuario pulse. Tampoco al redirigir se visita un servidor que no esté
en la lista. No se envía ninguna clave ni dato del usuario.
"""
import hashlib
import json
import math
import os
import queue
import re
import threading
import time
from urllib.parse import urljoin, urlsplit

from ..i18n import LocalizedError
from . import files as fs
from .cancel import Cancelled, check

HOSTS = frozenset(("huggingface.co", "files.pythonhosted.org"))
SUFFIXES = (".hf.co", ".huggingface.co")        # los almacenes a los que redirige
USER_AGENT = "Mozilla/5.0 (compatible; orange3-model-client/1.0)"
TIMEOUT = (10, 30)            # segundos para conectar y entre dos bloques de datos
MAX_REDIRECTS = 5
MAX_JSON = 32 << 20
RETRIES = 4
MAX_PAUSE = 30                # segundos entre dos intentos
CUTS = 5                      # veces que se sigue una descarga cortada sin avanzar nada
_CHUNK = 1 << 18


class SourceError(LocalizedError):
    """Un servidor no responde o devuelve algo que no sirve (el mensaje dice qué)."""


class Unreachable(SourceError):
    """No se ha podido preguntar: más tarde puede que sí."""


class TooMany(Unreachable):
    """El servidor limita las peticiones por minuto, y se ha llegado."""


def allowed(url):
    parts = urlsplit(url)
    host = parts.hostname or ""
    return parts.scheme == "https" and parts.port in (None, 443) and not parts.username \
        and (host in HOSTS or host.endswith(SUFFIXES))


class Digest:
    """Huella de un fichero: SHA-256, o la de git (SHA-1) que Hugging Face da de los pequeños."""

    def __init__(self, expected, size):
        self.expected = expected
        self.kind = expected.split(":", 1)[0] if ":" in expected else "sha256"
        if self.kind == "git":
            self._h = hashlib.sha1(b"blob %d\0" % size, usedforsecurity=False)
        elif self.kind == "sha256":
            self._h = hashlib.sha256()
        else:
            raise ValueError(expected)

    def update(self, block):
        self._h.update(block)

    def matches(self):
        return self._h.hexdigest() == self.expected.split(":", 1)[-1]


class Http:
    def __init__(self, session=None):
        self._session = session

    @property
    def session(self):
        if self._session is None:
            import requests
            self._session = requests.Session()
            self._session.trust_env = True          # respeta el proxy del sistema…
            self._session.auth = _no_auth           # …pero no manda lo que haya en ~/.netrc
            self._session.headers["User-Agent"] = USER_AGENT
        return self._session

    def open(self, url, headers=None, should_stop=None):
        """Respuesta abierta tras seguir las redirecciones una a una."""
        import requests
        wait = 1.0
        for attempt in range(RETRIES):
            check(should_stop)
            pause = wait
            try:
                target = url
                for _ in range(MAX_REDIRECTS + 1):
                    if not allowed(target):
                        raise SourceError("The address {} is not allowed.", target[:200])
                    answer = self._ask(target, headers or {}, should_stop)
                    if answer.status_code not in (301, 302, 303, 307, 308):
                        break
                    target = urljoin(target, answer.headers.get("Location", ""))
                    answer.close()
                else:
                    raise SourceError("Too many redirects.")
                if answer.status_code < 400:
                    return answer
                code, after = answer.status_code, _seconds_to_wait(answer.headers)
                answer.close()
                if code in (401, 403):
                    raise SourceError("The author of this model asks for an account: get it from "
                                      "its page.")
                if code != 429 and code < 500:
                    raise SourceError("The server answered with error {}.", code)
                pause = wait if after is None else after
                if code == 429:
                    problem = TooMany(
                        "Too many requests to {} in a short time: try again in {} min.",
                        urlsplit(url).hostname,
                        max(1, math.ceil((300 if after is None else after) / 60)))
                    if pause > MAX_PAUSE:              # insistir antes no sirve
                        raise problem
                else:
                    problem = Unreachable("The server answered with error {}.", code)
            except requests.RequestException as e:
                problem = Unreachable("No connection with {}.", urlsplit(url).hostname or "?")
                problem.__cause__ = e
            if attempt < RETRIES - 1:
                _sleep(min(pause, MAX_PAUSE), should_stop)
                wait *= 2
        raise problem

    def _ask(self, url, headers, should_stop):
        """La petición, en otro hilo si se puede parar: esperar a un servidor que no contesta
        no debe impedir parar ni cerrar el widget."""
        def ask():
            return self.session.request("GET", url, headers=headers, stream=True,
                                        timeout=TIMEOUT, allow_redirects=False)
        if should_stop is None:
            return ask()
        answers, gone = queue.SimpleQueue(), threading.Event()

        def work():
            try:
                answer = ask()
            except Exception as e:           # noqa: BLE001  (se lanza en el hilo que espera)
                answers.put((None, e))
                return
            answers.put((answer, None))
            if gone.is_set():
                answer.close()

        self.session                         # se crea aquí, no en varios hilos a la vez
        threading.Thread(target=work, daemon=True, name="fund-http").start()
        while True:
            try:
                answer, error = answers.get(timeout=.1)
            except queue.Empty:
                if should_stop():
                    gone.set()
                    raise Cancelled() from None
                continue
            if error is not None:
                raise error
            return answer

    def bytes(self, url, max_bytes=MAX_JSON, headers=None, should_stop=None):
        """Contenido completo de una respuesta pequeña."""
        import requests
        out, done = [], 0
        try:
            with self.open(url, headers, should_stop) as answer:
                for block in answer.iter_content(_CHUNK):
                    check(should_stop)
                    done += len(block)
                    if done > max_bytes:
                        raise SourceError("The file is larger than {} MB.", max_bytes >> 20)
                    out.append(block)
                return b"".join(out), answer
        except requests.RequestException as e:
            raise Unreachable("The connection was lost.") from e

    def json(self, url, should_stop=None, headers=False):
        """Lo que contesta el servidor; con ``headers``, también las cabeceras de la respuesta."""
        data, answer = self.bytes(url, should_stop=should_stop)
        try:
            found = json.loads(data.decode("utf-8"))
            return (found, answer.headers) if headers else found
        except ValueError as e:
            raise SourceError("The server sent an answer that cannot be read.") from e

    def range(self, url, start, size, should_stop=None):
        """``size`` bytes a partir de ``start``."""
        data, answer = self.bytes(url, size, {
            "Range": "bytes=%d-%d" % (start, start + size - 1),
            "Accept-Encoding": "identity"}, should_stop)
        if answer.status_code != 206:
            raise SourceError("The server sent an answer that cannot be read.")
        return data

    def download(self, url, path, size, digest, progress=None, should_stop=None):
        """Descarga en ``path`` un fichero de tamaño y huella conocidos.

        Lo que falte por bajar se sigue otro día: al parar queda ``path + ".part"``. Solo hay un
        ``path`` cuando está entero y su huella es la buena. ``progress(bytes)`` recibe lo que
        lleva de este fichero.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        partial = path + ".part"
        with fs.FileLock(path + ".lock").held(should_stop, timeout=24 * 3600):
            if os.path.exists(path):                  # la otra ventana la ha terminado
                return
            for again in (True, False):
                check_sum = Digest(digest, size)
                done = self._resume(partial, size, check_sum, should_stop)
                resumed = done > 0
                self._fetch(url, partial, size, done, check_sum, progress, should_stop)
                if check_sum.matches():
                    os.replace(partial, path)
                    return
                os.remove(partial)
                if not (again and resumed):           # si se seguía otra, se prueba desde cero
                    raise SourceError("The downloaded file does not match its checksum.")

    @staticmethod
    def _resume(partial, size, check_sum, should_stop):
        """Cuánto hay ya bajado, contado en la huella."""
        if not os.path.exists(partial):
            return 0
        if os.path.getsize(partial) > size:
            os.remove(partial)
            return 0
        with open(partial, "rb") as f:
            while True:
                check(should_stop)
                block = f.read(1 << 20)
                if not block:
                    return f.tell()
                check_sum.update(block)

    def _fetch(self, url, partial, size, done, check_sum, progress, should_stop):
        import requests
        cuts = 0
        with open(partial, "ab") as f:
            while done < size:
                before = done
                headers = {"Accept-Encoding": "identity"}
                if done:
                    headers["Range"] = "bytes=%d-" % done
                try:
                    with self.open(url, headers, should_stop) as answer:
                        if done and answer.status_code != 206:
                            raise SourceError("The server cannot continue this download. "
                                              "Delete it and start again.")
                        for block in answer.iter_content(_CHUNK):
                            check(should_stop)
                            done += len(block)
                            if done > size:
                                raise SourceError("The size of {} is not the declared one.",
                                                  os.path.basename(partial)[:-5])
                            f.write(block)
                            check_sum.update(block)
                            if progress:
                                progress(done)
                    if done < size:
                        raise requests.ConnectionError("short answer")
                except requests.RequestException as e:
                    cuts = 0 if done > before else cuts + 1
                    if cuts >= CUTS:
                        raise Unreachable("The connection was lost. What was downloaded is "
                                          "kept: try again to continue.") from e
                    _sleep(1 + cuts, should_stop)


def _seconds_to_wait(headers):
    """Lo que pide esperar una respuesta, o ``None``. Hugging Face lo dice en ``RateLimit``."""
    after = headers.get("Retry-After", "")
    if after.isdigit():
        return float(after)
    limit = re.search(r"\br=0\b.*\bt=(\d+)", headers.get("RateLimit", ""))
    return float(limit[1]) if limit else None


def _no_auth(request):
    return request


def _sleep(seconds, should_stop):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        check(should_stop)
        time.sleep(min(.1, seconds))
