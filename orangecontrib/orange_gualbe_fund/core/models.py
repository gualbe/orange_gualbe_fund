# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Usar un modelo guardado: junta el almacén, el catálogo y el proceso motor.

    models = Models()
    answer = models.predict_table(version, X, y, new, "classification", classes=3)
    answer.arrays["proba"], answer.warnings, answer.device

Todo bloquea hasta terminar: en un widget va en otro hilo, con ``progress`` y ``should_stop``.
"""
from dataclasses import dataclass, field, replace

import numpy as np

from . import adapters, areas, sources, transfer
from .adapters.base import ModelError, Sizes, check_limits
from .catalog import CLASSIFICATION, REGRESSION, Catalog, same_repo
from .client import Client
from .engine import Engine
from .http import Http
from .store import Store


@dataclass(frozen=True)
class Series:
    """Una serie: ``target`` es de pasos, o de variables × pasos.

    ``past`` y ``future`` son covariables por nombre. Una que se conoce en el futuro va en las
    dos: sus valores hasta ahora en ``past`` y los del horizonte en ``future``.
    """
    target: np.ndarray
    past: dict = field(default_factory=dict)
    future: dict = field(default_factory=dict)


class Models:
    """Puerta de entrada del núcleo. Se puede compartir entre widgets y entre hilos."""

    def __init__(self, root=None, gpu_memory_gb=None, http=None, client=None):
        self.store = Store(root)
        self.catalog = Catalog()
        self.engine = Engine(self.store.root)
        self.client = client or Client(self.engine, gpu_memory_gb=gpu_memory_gb)
        self.http = http or Http()

    def close(self):
        """Cierra el proceso motor. La siguiente petición lanza otro."""
        self.client.close(wait=False)

    # -- modelos -------------------------------------------------------------------------

    def search(self, text="", pipeline=None, after=None, should_stop=None):
        """``sources.search``. Los modelos del catálogo salen como lo que son: se saben usar
        aunque su ficha no lo diga, y conservan sus tareas, sus áreas, sus condiciones, su tamaño
        y la vía para conseguirlos."""
        found = sources.search(self.http, text, pipeline, should_stop=should_stop, after=after)
        for m in found.rows:
            known = self.reviewed(m["repo"])
            if known is not None:
                m.update(adapter=known.adapter, access=known.access, size=known.size, safe=True,
                         tasks=known.tasks, declared=(),
                         areas=dict.fromkeys(known.areas, areas.REVIEWED),
                         restricted=known.licence.restricted or m["restricted"])
        return found

    def reviewed(self, repo):
        """El modelo del catálogo de un repositorio, o ``None``. Sin red."""
        return next((e for e in self.catalog if same_repo(e.repo, repo)), None)

    def also(self, pipeline, rows, text=""):
        """Los del catálogo que hacen la tarea ``pipeline`` y no están en ``rows``, sin usar la red.

        Hugging Face busca por lo que declaran los autores, y algunos no lo declaran todo: TabPFN
        predice valores y solo dice que clasifica.
        """
        data, (task, *_) = sources.TASK_OF[pipeline]
        words = text.lower().split()
        return [e for e in self.catalog.filter(data, task)
                if not any(same_repo(e.repo, m["repo"]) for m in rows)
                and all(w in " ".join((e.name, e.family, e.repo)).lower() for w in words)]

    def describe(self, repo, should_stop=None):
        """Ficha de cualquier modelo de Hugging Face.

        Si está en el catálogo, es la del catálogo; y si su autor lo ha cambiado desde que se
        revisó, o es una copia de sus pesos en otro repositorio, conserva sus condiciones y la vía
        para conseguirlo.
        """
        entry = sources.describe(self.http, repo, should_stop)
        copied = self.catalog.of_weights(entry.weights)
        for known in self.catalog:
            if same_repo(known.repo, entry.repo) or known is copied:
                if known.commit == entry.commit and same_repo(known.repo, entry.repo):
                    return known
                return replace(
                    entry, adapter=known.adapter, options=known.options, limits=known.limits,
                    access=known.access, forbids=known.forbids, tasks=known.tasks,
                    areas=known.areas, declared=(),
                    licence=replace(known.licence, text_id=entry.licence.text_id,
                                    restricted=known.licence.restricted
                                    or entry.licence.restricted))
        return entry

    def download(self, entry, progress=None, should_stop=None):
        return sources.download(self.store, entry, self.http, self.client, progress, should_stop)

    def sign_in(self, entry, progress=None, should_stop=None):
        """Consigue un modelo de los que piden iniciar sesión, con la biblioteca de sus autores.

        Abre el navegador del usuario, que inicia sesión y acepta la licencia en la web de ellos.
        Al volver, esa misma biblioteca baja los pesos. ``progress(etapa, hecho, total)``.
        """
        with Client(self.engine, network=True) as client:
            return sources.sign_in(self.store, entry, self.engine, client, self.client, progress,
                                   should_stop)

    def export_version(self, version, path, include_base=True, progress=None, should_stop=None):
        return transfer.export_version(self.store, version, path, include_base, progress,
                                       should_stop)

    def import_version(self, path, progress=None, should_stop=None):
        return transfer.import_version(self.store, path, self.catalog.of_origin, progress,
                                       should_stop, by_weights=self.catalog.of_weights)

    def limits(self, manifest):
        """Límites recomendados del modelo del que sale una versión."""
        while manifest["origin"] is None and manifest["base"]:
            manifest = self.store.get(manifest["base"])
        entry = self.catalog.of_origin(manifest["origin"]) if manifest["origin"] else None
        return entry.limits if entry else {}

    # -- uso -----------------------------------------------------------------------------

    def _run(self, op, version, data, params, arrays, sizes=None, device="auto", options=None,
             progress=None, should_stop=None):
        if device not in ("auto", "cpu", "gpu"):
            raise ValueError(device)
        lease = self.store.lease(version)            # que no la borren mientras se usa
        try:
            m = self.store.get(version)
            adapter = adapters.get(m["adapter"])
            if adapter.data != data or op not in adapter.can:
                raise ModelError("This model cannot do that.")
            warnings = check_limits(adapter, self.limits(m), sizes) if sizes else []
            params = dict(params, model=self.store.spec(version), device=device,
                          options=dict(options or {}))
            answer = self.client.request(op, params, arrays, progress, should_stop)
            return replace(answer, warnings=tuple(warnings) + answer.warnings)
        finally:
            lease.release()

    def predict_table(self, version, x, y, new, task, classes=None, categorical=(),
                      quantiles=(), **kw):
        """Aprende de ``x, y`` y predice ``new``.

        Clasificación: ``y`` es el índice de la clase, y sale ``proba`` (filas × ``classes``).
        Regresión: ``prediction`` y, si se piden, ``quantiles`` (filas × cuantiles).
        """
        x, new = np.asarray(x, dtype=np.float64), np.asarray(new, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if task not in (CLASSIFICATION, REGRESSION) or (task == CLASSIFICATION and not classes):
            raise ValueError(task)
        if task not in self.store.get(version)["tasks"]:
            raise ModelError("This model cannot do that.")
        sizes = Sizes(rows=len(x), columns=x.shape[1] if x.ndim == 2 else None,
                      classes=classes if task == CLASSIFICATION else None)
        return self._run("predict", version, "table", {
            "task": task, "classes": classes, "categorical": list(categorical),
            "quantiles": list(quantiles)}, {"X_train": x, "y_train": y, "X_test": new},
            sizes, **kw)

    def predict_series(self, version, series, horizon, quantiles=(.1, .5, .9), **kw):
        """Pronostica varias series (``Series``, todas con las mismas covariables).

        ``quantiles`` (variables × horizonte × cuantiles) y ``prediction`` llevan una fila por
        variable de cada serie, en orden.
        """
        params, arrays = _series(series)
        longest = max((a.shape[-1] for n, a in arrays.items() if n.startswith("target")),
                      default=0)
        return self._run("predict", version, "series", dict(
            params, horizon=int(horizon), quantiles=list(quantiles)), arrays,
            Sizes(context=longest, horizon=int(horizon)), **kw)

    def embed_series(self, version, series, **kw):
        """``embedding``: una fila por variable de cada serie. Las covariables no cuentan."""
        params, arrays = _series([replace(s, past={}, future={}) for s in series])
        return self._run("embed", version, "series", params, arrays, **kw)

    def predict_images(self, version, images, labels=None, template=None, **kw):
        """Clasifica imágenes: con las clases del modelo o, si las toma por su nombre, con
        ``labels``. Las que no se pueden abrir salen en ``data["failures"]`` y con NaN."""
        params, arrays = _images(images)
        if labels is not None:
            params["labels"] = [str(v) for v in labels]
        if template is not None:
            params["template"] = str(template)
        return self._run("predict", version, "image", params, arrays, **kw)

    def embed_images(self, version, images, strict=True, **kw):
        """``embedding``: una fila por imagen. Si no se puede abrir ninguna es un error, salvo con
        ``strict=False``: entonces solo salen las causas, en ``data["failures"]``."""
        params, arrays = _images(images)
        params["strict"] = bool(strict)
        return self._run("embed", version, "image", params, arrays, **kw)


    def thumbnails(self, paths, size=8, progress=None, should_stop=None):
        """``pixels``: cada imagen reducida a ``size`` × ``size``, en una fila. No usa ningún
        modelo; las que no se pueden abrir salen en ``data["failures"]`` y con NaN."""
        return self.client.request("thumbnails", {"paths": [str(p) for p in paths], "size": size},
                                   {}, progress, should_stop)

    def memory(self):
        """``(RAM, memoria de la GPU)`` del proceso motor, con todo lo que tiene cargado."""
        data = self.client.request("status").data
        return data["ram_bytes"], data["gpu_bytes"]


def _series(series):
    series = list(series)
    if not series:
        raise ModelError("There are no series.")
    past, future = list(series[0].past), list(series[0].future)
    arrays = {}
    for i, s in enumerate(series):
        if set(s.past) != set(past) or set(s.future) != set(future):
            raise ModelError("The covariates of series {} do not match it.", i + 1)
        arrays["target/%d" % i] = np.atleast_2d(np.asarray(s.target, dtype=np.float64))
        for kind, names, values in (("past", past, s.past), ("future", future, s.future)):
            if names:
                rows = [np.asarray(values[n], dtype=np.float64).ravel() for n in names]
                if len({len(r) for r in rows}) > 1:
                    raise ModelError("The covariates of series {} do not match it.", i + 1)
                arrays["%s/%d" % (kind, i)] = np.stack(rows)
    return {"series": len(series), "past": past, "future": future}, arrays


def _images(images):
    """Rutas de ficheros, o matrices de alto × ancho × 3 en uint8."""
    images = list(images)
    if images and isinstance(images[0], np.ndarray):
        return {}, {"image/%d" % i: a for i, a in enumerate(images)}
    return {"paths": [str(p) for p in images]}, {}
