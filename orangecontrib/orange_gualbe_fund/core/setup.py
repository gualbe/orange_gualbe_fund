# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Qué falta para usar un modelo, y hacerlo de una vez: motor, sus añadidos y los pesos.

``pending`` solo mira el disco. ``prepare`` usa la red: solo debe llamarlo el clic del usuario.
"""
import os
from dataclasses import dataclass, field
from typing import Optional

from . import adapters, sources
from .adapters.base import ModelError
from .catalog import DIRECT, GATED, LOGIN, Entry
from .engine import DAMAGED, READY
from .files import free_space
from .store import StoreError

MB = 1 << 20


@dataclass(frozen=True)
class Pending:
    """Lo que hay que hacer antes de poder usar un modelo, con lo que cuesta."""
    ref: object = None
    problem: Optional[Exception] = None    # no se puede preparar aquí, y por qué
    install: tuple = ()                    # partes del motor que faltan
    repair: tuple = ()                     # y las que están dañadas
    entry: Optional[Entry] = None          # modelo por descargar
    listed: Optional[dict] = None          # o su fila de la búsqueda: falta pedir su ficha
    accept: bool = False                   # hay que aceptar antes sus condiciones
    login: bool = False                    # se consigue iniciando sesión en la web de sus autores
    download: int = 0                      # bytes por bajar
    space: int = 0                         # bytes que ocupará, con lo que hace falta mientras
    free: int = 0
    sizes: dict = field(default_factory=dict)   # {"engine": (bajar, ocupar), "model": bytes}

    @property
    def ready(self):
        return not (self.problem or self.install or self.repair or self.entry or self.listed)

    @property
    def fits(self):
        return self.free >= self.space


def pending(models, ref=None, entry=None, listed=None):
    """``Pending`` de un modelo (una referencia, su ficha o, si aún no se tiene, su fila de la
    búsqueda, con el tamaño aproximado o ``None``), o del motor solo."""
    engine, store = models.engine, models.store
    out = {"ref": ref, "free": free_space(store.root)}
    if engine.problem:
        return Pending(problem=engine.problem, **out)
    parts, known = ["base"], ref is not None or entry is not None
    version = entry.version_id if entry is not None else ref.version if ref is not None else None
    manifest = name = None
    if listed is not None and not known:
        name = listed["adapter"]
    elif known:
        try:
            manifest = store.get(version)
            _complete(store, manifest)
        except StoreError:
            manifest = None
            if entry is None:
                entry = _entry(models, ref)
        name = manifest["adapter"] if manifest else entry.adapter if entry else None
        if manifest is None:
            if entry is None:
                return Pending(problem=ModelError(
                    "{} is not on this computer and is not in the catalogue. Import it, or choose "
                    "another model.", ref.name), **out)
            if entry.adapter is None or entry.adapter not in adapters.names():
                return Pending(problem=ModelError(
                    "This add-on cannot use {} yet.", entry.name), **out)
            if entry.access == GATED:
                return Pending(problem=ModelError(
                    "The authors of {} ask you to request access on its page, and this add-on "
                    "cannot do that.", entry.name), **out)
    extra = getattr(adapters.get(name), "extra", "base") if name else "base"
    if extra != "base":
        if extra not in engine.parts:
            return Pending(problem=ModelError(
                "The engine for {} is not available on this system.", name), **out)
        parts.append(extra)
    states = {p: engine.status(p) for p in parts}
    out["install"] = tuple(p for p in parts if states[p] not in (READY, DAMAGED))
    out["repair"] = tuple(p for p in parts if states[p] == DAMAGED)
    down = space = 0
    sizes = {}
    for p in out["install"] + out["repair"]:
        plan = engine.plan(p)
        down += plan.download
        space += int(1.1 * (plan.download + plan.installed))
        a, b = sizes.get("engine", (0, 0))
        sizes["engine"] = a + plan.download, b + plan.installed
    if known and manifest is None:
        left, _ = sources.missing(store, entry)
        sizes["model"] = left
        # lo que llega para convertir está en el disco dos veces durante un momento
        twice = entry.access == LOGIN or any(f.convert for f in entry.files)
        down, space = down + left, space + int(left * (2.2 if twice else 1.05))
        out.update(entry=entry, login=entry.access != DIRECT,
                   accept=not store.is_accepted(entry.licence_record()))
    elif listed is not None and not known:
        sizes["model"] = listed["size"]
        left = listed["size"] or 0
        down, space = down + left, space + int(left * 1.05)
        out.update(listed=listed, accept=listed["restricted"])
    return Pending(download=down, space=space, sizes=sizes, **out)


def _complete(store, manifest):
    """Falla si a una versión, o a su base, le falta algún fichero."""
    store.spec(manifest["id"])


def _entry(models, ref):
    """La ficha del catálogo de una referencia, solo si es exactamente esa versión."""
    for e in models.catalog:
        if e.version_id == ref.version:
            return e
    return None


def prepare(models, what, progress=None, should_stop=None):
    """Hace lo que dice ``what`` (``Pending``). ``progress(etapa, hecho, total)``.

    Las condiciones ya tienen que estar aceptadas: aquí no se aceptan por nadie.
    """
    if what.problem:
        raise what.problem
    if what.listed is not None:
        raise ValueError("falta su ficha")
    if what.entry is not None:
        models.store.require_accepted(what.entry.licence_record())
    for part in what.repair:
        models.engine.repair(part, models.http, progress, should_stop)
    for part in what.install:
        models.engine.install(part, models.http, progress, should_stop)
    if what.install or what.repair:
        models.client.close()          # uno que ya estuviera en marcha no ve las partes nuevas
    if what.entry is None:
        return None
    if what.login:
        return models.sign_in(what.entry, progress, should_stop)

    def step(done, total):
        if progress is not None:
            progress("Downloading the model", done, total)
    return models.download(what.entry, step, should_stop)


def total_memory():
    """Bytes de memoria del ordenador, o ``None`` si no se sabe."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        pass
    try:
        import psutil
        return psutil.virtual_memory().total
    except ImportError:
        return None


# Lo que gasta el motor aparte de los pesos. Medido en un Mac: de 300 a 500 MB en el procesador, y
# picos de hasta 1.600 con imágenes en la tarjeta gráfica
ENGINE_MEMORY = 1600 * MB


def needed_memory(size):
    """Memoria aproximada para usar un modelo cuyos pesos ocupan ``size`` bytes."""
    return ENGINE_MEMORY + int(1.5 * size)


def fits_here(models, entry=None, size=None):
    """``None`` si un modelo cabe en este ordenador, o el mensaje de por qué no. Sin su ficha, por
    su tamaño (``size``), solo se mira la memoria."""
    from ..i18n import LocalizedMessage
    memory = total_memory()
    need = needed_memory(entry.size if entry is not None else size)
    if memory is not None and need > .6 * memory:
        return LocalizedMessage("It needs about {} GB of memory, and this computer has {}.",
                                round(need / 2 ** 30, 1), round(memory / 2 ** 30))
    if entry is None:
        return None
    left, _ = sources.missing(models.store, entry)
    free = free_space(models.store.root)
    if left * 1.05 > free:
        return LocalizedMessage("It takes {} MB, and there are {} MB free.", int(left * 1.05) >> 20,
                                free >> 20)
    return None
