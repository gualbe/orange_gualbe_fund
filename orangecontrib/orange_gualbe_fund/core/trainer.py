# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""De un encargo de entrenamiento a una versión guardada en el almacén.

``train`` empieza un entrenamiento o sigue el que hubiera con los mismos datos y ajustes. Va en un
proceso motor suyo, con menos prioridad, y así los demás widgets siguen funcionando. Parar es
pausar: lanza ``Cancelled`` y lo hecho se queda guardado.
"""
import os
import statistics
import time
from dataclasses import dataclass, field

from . import adapters, design as designs, files as fs, recipe as recipes, seen, setup
from ..i18n import LocalizedMessage
from .adapters.base import ModelError
from .cancel import Cancelled
from .catalog import EMBEDDING, IMAGE, TABLE
from .reference import ModelRef
from .store import StoreError, new_manifest
from .training import Trainings, key_of

TOGETHER = 2                  # entrenamientos a la vez: cada uno puede usar GPU_SHARE de la memoria
GRACE = 120                   # segundos para acabar el paso y guardar al pausar
MAX_HISTORY = 400


@dataclass
class Order:
    """Todo lo que decide el resultado de un entrenamiento, y cómo se llamará."""
    design: designs.Design
    task: str
    recipe: dict
    params: dict                  # lo que recibe el adaptador (``classes``, ``cuts``, ``paths``…)
    arrays: dict
    prints: list                  # huellas de los datos: matrices y contenido de las imágenes
    data: dict = field(default_factory=dict)     # qué se anota de los datos: nunca nombres
    record: seen.Record = None      # con qué filas aprende, si son del usuario
    device: str = "auto"
    settings: dict = field(default_factory=dict)      # para volver a ellos; no salen del equipo

    @property
    def key(self):
        d = self.design
        params = {k: v for k, v in self.params.items() if not k.startswith("paths")}
        return key_of(1, d.mode, d.base.version if d.base is not None else d.config(),
                      self.task, recipes.check(self.recipe), params, self.prints)


@dataclass
class Trained:
    """Lo que sale de un entrenamiento."""
    manifest: dict                # la versión nueva, o ``None`` si entrenar no ha mejorado el modelo
    history: list
    best: int
    step: int
    why: str
    seconds: float
    device: str = ""
    gpu_bytes: int = 0
    warnings: tuple = ()
    again: bool = False           # ya se había entrenado igual: no se ha repetido


def cannot_tune(models, ref):
    """``None`` si un modelo se puede ajustar, o el mensaje de por qué no. Mira solo el disco."""
    entry = next((e for e in models.catalog if e.version_id == ref.version), None)
    try:
        manifest = models.store.get(ref.version)
    except Exception:  # pylint: disable=broad-except
        manifest = None
    up = manifest
    while up is not None and up["origin"] is None and up["base"]:
        try:
            up = models.store.get(up["base"])
        except Exception:  # pylint: disable=broad-except
            up = None
    if entry is None and up is not None and up["origin"]:
        entry = models.catalog.of_origin(up["origin"])
    name = (entry.adapter if entry else None) or (manifest["adapter"] if manifest else None)
    options = (entry.options if entry else None) or (manifest["options"] if manifest else {})
    if name is None:
        return LocalizedMessage("{} is not on this computer: get it in Model Explorer.", ref.name)
    if name == "chronos" and options.get("generation") != 2:
        return LocalizedMessage(
            "{} cannot be adjusted yet: its authors have not published how to do it. Chronos-2 can "
            "be adjusted.", ref.name)
    if name == "tabpfn":
        return LocalizedMessage(
            "{} cannot be adjusted here: its licence limits what can be made with it, and this "
            "add-on only adjusts models that allow it plainly. TabICL can be adjusted.", ref.name)
    if "fit" not in adapters.get(name).can:
        return LocalizedMessage("This add-on cannot adjust {} yet.", ref.name)
    return None


def problem(models, order):
    """``LocalizedMessage`` de por qué no se puede empezar, o ``None``."""
    d = order.design
    if d.base is not None:
        found = cannot_tune(models, d.base)
        if found is not None:
            return found
        m = models.store.get(d.base.version)
        base, before = m["base"], m["recipe"]
        if base and before.get("mode") in (designs.LORA, designs.LAST) and (
                before["mode"] != d.mode or d.mode == designs.LORA
                and before.get("rank") != d.rank):
            return LocalizedMessage("To go on training a version, use the same way of adjusting it: "
                                    "the same layers and the same size.")
    else:
        found = next(iter(d.problems()), None)
        if found is not None:
            return found
    busy = [j for j in Trainings(models.store.root).all() if j.running and j.key != order.key]
    if len(busy) >= TOGETHER:
        return LocalizedMessage("{} trainings are already running on this computer: wait for one to "
                                "finish, or pause it.", len(busy))
    return recipes.fits(d, recipes.with_columns(d, order.recipe, order.data.get("columns")),
                        parameters(models, d), setup.total_memory())


def parameters(models, d):
    """Los de todo el modelo que se entrena, aprendan o no. Vale también sin descargar su base."""
    if d.base is None:
        return d.parameters
    size, up = 0, d.base.version
    while up:
        try:
            m = models.store.get(up)
        except StoreError:
            size += next((e.size or 0 for e in models.catalog if e.version_id == up), 0)
            break
        size, up = size + sum(f["size"] for f in m["files"].values()), m["base"]
    # en los de tablas, clasificar y predecir valores van en dos partes
    return size // (8 if d.data == TABLE else 4)


def pace(models, data):
    """Cuántas veces tarda este equipo lo que ``recipes.seconds`` calcula, según lo que ya ha
    entrenado con ese tipo de datos. ``None``: aún nada."""
    out = []
    for m in models.store.versions(kind="own"):
        t, recipe = m["training"], m["recipe"]
        ref = ModelRef.of_manifest(m, models.catalog)
        if not t or m["imported"] or ref is None or ref.data != data or not t["step"]:
            continue
        try:
            d = designs.Design.from_dict(dict(recipe["design"], name="x", base=ref.to_dict()))
            out.append(t["seconds"] / recipes.seconds(
                d, recipes.with_columns(d, recipe, (m["data"] or {}).get("columns")),
                parameters(models, d), t["step"]))
        except (ModelError, KeyError, TypeError, ZeroDivisionError):
            continue
    return statistics.median(out[-5:]) if out else None


def existing(models, key):
    """La versión que salió de un entrenamiento idéntico, o ``None``."""
    return next((m for m in models.store.versions(kind="own")
                 if m["recipe"].get("key") == key and m["imported"] is None), None)


def _outcome(manifest, again=False):
    t = manifest["training"]
    return Trained(manifest, t["history"], t["best"], t["step"], t["why"], t["seconds"],
                   t["device"], t["gpu_bytes"], again=again)


def _summary(history):
    """La curva, con un número razonable de puntos para guardarla."""
    if len(history) <= MAX_HISTORY:
        return history
    step = -(-len(history) // MAX_HISTORY)
    return history[::step] + ([history[-1]] if (len(history) - 1) % step else [])


def train(models, order, progress=None, on_event=None, should_stop=None, finish=False):
    """``Trained``. ``on_event(datos)``: cómo va, varias veces por segundo como mucho.

    ``finish``: no seguir entrenando y quedarse con lo mejor que haya.
    """
    store, d, key = models.store, order.design, order.key
    old = existing(models, key)
    if old is not None:
        return _outcome(old, True)
    found = problem(models, order)
    if found is not None:
        raise ModelError(found.key, *found.fmt)
    jobs, leases = Trainings(store.root), []
    start = d.base.version if d.base is not None else None
    base = parent = spec = None
    if start is not None:
        m = store.get(start)
        base, parent = m["base"] or start, start if m["kind"] == "own" else None
        store.require_accepted(m["licence"])
    try:
        for v in {start, base} - {None}:
            leases.append(store.lease(v))
        if start is not None:
            spec = store.spec(start)
        info = {"format": 1, "name": d.name, "design": d.to_dict(), "recipe": dict(order.recipe),
                "task": order.task, "data": order.data, "settings": order.settings, "base": base,
                "parent": parent, "created": time.time()}
        job = jobs.get(key)
        if job is not None and job.running:
            raise ModelError("This training is already running in another window.")
        folder = jobs.begin(key, info)
        adapter = spec["adapter"] if spec else d.adapter
        params = dict(order.params, folder=folder, adapter=adapter, model=spec, task=order.task,
                      options=spec["options"] if spec else d.options, recipe=order.recipe,
                      device=order.device, who=fs.application(), finish=bool(finish))
        if spec is None:
            params["config"] = d.config()
        total = setup.total_memory()
        client = models.client.another(
            recipes.GPU_SHARE * total / 2 ** 30 if total else None)
        try:
            answer = client.request("fit", params, order.arrays, progress, should_stop, on_event,
                                    GRACE)
        except Cancelled:
            raise
        except Exception:
            _forget(jobs, key)
            raise
        finally:
            client.close(wait=False)
        got = answer.data
        if start is not None and not got["best"]:
            manifest = None                      # no mejora lo que ya había: no se guarda
        else:
            manifest = _save(models, order, key, folder, got, answer, base, parent, adapter)
    finally:
        for lease in leases:
            lease.release()
    jobs.remove(key)
    return Trained(manifest, got["history"], got["best"], got["step"], got["why"], got["seconds"],
                   answer.device or "", got["gpu_bytes"], tuple(answer.warnings))


def _forget(jobs, key):
    """Quita un entrenamiento que ha fallado sin nada guardado: seguirlo sería empezar."""
    job = jobs.get(key)
    if job is not None and not job.step and not job.running:
        jobs.remove(key)


def _save(models, order, key, folder, got, answer, base, parent, adapter):
    store, d = models.store, order.design
    if d.base is not None:
        above = store.get(d.base.version)
        tasks = [order.task] if d.data == TABLE else (
            [EMBEDDING] if d.data == IMAGE else list(above["tasks"]))
        licence, options = above["licence"], above["options"] if above["base"] else {}
    else:
        tasks, options = list(d.tasks), d.options
        licence = {"id": "own", "name": "Own model", "url": "", "restricted": False,
                   "text_id": "", "subject": d.name}
    maps = seen.inherited(store, parent, base)
    if order.record is not None:
        maps = [order.record.public] + maps
    out = os.path.join(folder, "out")
    manifest = store.add(new_manifest(
        d.name, adapter, tasks, licence, parent=parent, base=base, options=options,
        recipe=dict(order.recipe, key=key, design=_plain(d)), seed=order.recipe["seed"],
        data=order.data, libraries=got.get("libraries") or {},
        training={"history": _summary(got["history"]), "best": got["best"], "step": got["step"],
                  "why": got["why"], "seconds": round(got["seconds"], 2),
                  "device": answer.device or "", "gpu_bytes": got["gpu_bytes"],
                  "learning": got["learning"], "seen": maps[:seen.MOST]}),
        {n: os.path.join(out, n) for n in got["files"]})
    if order.record is not None:
        order.record.save(store.root, manifest["id"])
    return manifest


def _plain(design):
    """El diseño, para el manifiesto: de su modelo basta la versión, que ya va en ``base``."""
    out = design.to_dict()
    out.pop("base")
    out.pop("name")
    return out

