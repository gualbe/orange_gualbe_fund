# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Catálogo revisado de modelos descargables (``catalog.json``).

Cada entrada fija el commit y la huella de sus ficheros. Los textos van en los dos idiomas.
"""
import json
import os
import re
from dataclasses import dataclass, field, replace
from typing import Optional

from .areas import AREAS
from .http import Digest
from .store import check_file_name, slug

TABLE, SERIES, IMAGE = DATA_KINDS = ("table", "series", "image")
CLASSIFICATION, REGRESSION, FORECAST, EMBEDDING, ZERO_SHOT = TASKS = (
    "classification", "regression", "forecast", "embedding", "zero-shot")
DIRECT, LOGIN, GATED = ACCESS = ("direct", "login", "gated")
_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "catalog.json")
_REPO = re.compile(r"[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}\Z", re.ASCII)
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")


def same_repo(a, b):
    """Si dos nombres son el mismo repositorio. Hugging Face no distingue mayúsculas.

    Todo el que compare nombres de repositorio debe pasar por aquí: de ello depende que un
    modelo restringido no entre como libre.
    """
    return str(a).strip().casefold() == str(b).strip().casefold()


@dataclass(frozen=True)
class RemoteFile:
    """Un fichero del repositorio de origen y cómo queda guardado."""
    path: str                     # en el origen
    size: int
    digest: str                   # SHA-256, o "git:<sha1>" en los pequeños
    name: str = ""                # en el almacén; por defecto, igual que en el origen
    convert: str = ""             # "tabicl": .ckpt que se convierte en el proceso motor
    converted: dict = field(default_factory=dict)     # huella de lo que sale al convertir

    @property
    def target(self):
        return self.name or self.path


@dataclass(frozen=True)
class Licence:
    id: str
    name: str
    url: str
    restricted: bool
    text_id: Optional[str] = None                     # huella del texto que se acepta
    summary: dict = field(default_factory=dict)       # {"en", "es"}


@dataclass(frozen=True)
class Entry:
    """Ficha de un modelo descargable. ``None`` en ``adapter``: aún no se sabe usar."""
    key: str
    name: str
    family: str
    data: str                                         # table, series o image
    tasks: tuple
    repo: str
    commit: str
    files: tuple
    licence: Licence
    adapter: Optional[str]
    options: dict = field(default_factory=dict)
    access: str = DIRECT
    published: str = ""
    parameters: Optional[int] = None
    can_tune: bool = False
    limits: dict = field(default_factory=dict)
    trained_on: dict = field(default_factory=dict)    # {"en", "es"}
    notes: dict = field(default_factory=dict)
    forbids: tuple = ()                               # p. ej. "distillation"
    reviewed: bool = True                             # False: viene de la búsqueda en vivo
    areas: tuple = ()                                 # de ``areas.AREAS``
    declared: tuple = ()          # ((datos, tareas), …) que declaran sus autores, sin revisar

    @property
    def works(self):
        """``((datos, tareas), …)`` que se enseñan: lo revisado o, si no, lo declarado."""
        return self.declared or ((self.data, self.tasks),)

    @property
    def size(self):
        return sum(f.size for f in self.files)

    @property
    def weights(self):
        """Huellas SHA-256 de sus ficheros de pesos, tal como llegan y ya convertidos."""
        found = [f.digest for f in self.files if f.target.endswith(".safetensors") or f.convert]
        for f in self.files:
            found += [d for n, d in f.converted.items() if n.endswith(".safetensors")]
        return frozenset(found)

    @property
    def page(self):
        return "https://huggingface.co/" + self.repo

    @property
    def version_id(self):
        """El mismo modelo tiene el mismo nombre en todas partes: no se guarda dos veces."""
        return "%s-%s" % (slug(self.key), self.commit[:12])

    def url(self, file):
        return "https://huggingface.co/%s/resolve/%s/%s" % (self.repo, self.commit, file.path)

    def origin(self):
        return {"source": "huggingface", "repo": self.repo, "commit": self.commit,
                "key": self.key, "url": self.page}

    def licence_record(self):
        """Lo que se apunta en cada versión, y lo que se acepta."""
        lic = self.licence
        return {"id": lic.id, "name": lic.name, "url": lic.url, "restricted": lic.restricted,
                "text_id": lic.text_id, "subject": self.repo}

    def matches(self, contents):
        """Si unos ficheros ``{nombre: ruta}`` son exactamente los de esta entrada."""
        expected = {}
        for f in self.files:
            expected.update(f.converted if f.convert else {f.target: f.digest})
        if set(expected) != set(contents):
            return False
        for name, wanted in expected.items():
            digest = Digest(wanted, os.path.getsize(contents[name]))
            with open(contents[name], "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    digest.update(block)
            if not digest.matches():
                return False
        return True


def _entry(raw):
    raw = dict(raw)
    raw["files"] = tuple(RemoteFile(**f) for f in raw["files"])
    raw["licence"] = Licence(**raw["licence"])
    for key in ("tasks", "forbids", "areas"):
        raw[key] = tuple(raw.get(key, ()))
    return check_entry(Entry(**raw))


def check_entry(e):
    """Un catálogo mal escrito debe fallar aquí, no a mitad de una descarga."""
    ok = (_REPO.match(e.repo) and _COMMIT.match(e.commit) and e.data in DATA_KINDS
          and e.tasks and set(e.tasks) <= set(TASKS) and e.access in ACCESS
          and (not e.licence.restricted or e.licence.url) and set(e.areas) <= set(AREAS))
    if not ok:
        raise ValueError(e.key)
    for f in e.files:
        if f.size <= 0 or not re.match(r"(git:[0-9a-f]{40}|[0-9a-f]{64})\Z", f.digest):
            raise ValueError("%s: %s" % (e.key, f.path))
        if not f.convert:
            check_file_name(f.target)
    return e


class Catalog:
    def __init__(self, path=_PATH):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        self.updated = raw["updated"]
        licences = raw["licences"]
        self.entries = tuple(
            _entry(dict(e, licence=licences[e["licence"]] if isinstance(e["licence"], str)
                        else dict(licences[e["licence"]["ref"]],
                                  text_id=e["licence"]["text_id"])))
            for e in raw["models"])
        if len({e.key for e in self.entries}) != len(self.entries):
            raise ValueError("duplicate keys")

    def __iter__(self):
        return iter(self.entries)

    def __len__(self):
        return len(self.entries)

    def get(self, key):
        for e in self.entries:
            if e.key == key:
                return e
        raise KeyError(key)

    def of_origin(self, origin):
        """La entrada de la que salió una versión, o ``None``."""
        for e in self.entries:
            if same_repo(origin.get("repo"), e.repo) and origin.get("commit") == e.commit \
                    and origin.get("key") in (e.key, None):
                return e
        # otro commit, o una clave cambiada: las condiciones del modelo siguen siendo las suyas
        for e in self.entries:
            if same_repo(origin.get("repo"), e.repo):
                return replace(e, files=(), reviewed=False)
        return None

    def of_weights(self, digests):
        """La entrada a la que pertenecen unos pesos por su huella, o ``None``.

        Sirve para lo que llega sin decir de dónde sale, o mintiendo. Unos pesos modificados,
        aunque sea en un bit, tienen otra huella y no se reconocen.
        """
        digests = set(digests)
        found = [e for e in self.entries if e.weights & digests]
        return next((e for e in found if e.licence.restricted), found[0] if found else None)

    def filter(self, data=None, task=None, restricted=None, max_bytes=None):
        return [e for e in self.entries
                if data in (None, e.data) and (task is None or task in e.tasks)
                and restricted in (None, e.licence.restricted)
                and (max_bytes is None or e.size <= max_bytes)]
