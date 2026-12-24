# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""TimesFM 3.0, de Google (biblioteca ``timesfm``). Los pesos no son de uso comercial."""
import numpy as np

from .base import Loaded
from .series import SeriesAdapter


def alike(items, patch, longest):
    """Índices de las series que se pueden calcular juntas sin que cambie ninguna.

    La biblioteca rellena las de una tanda hasta la más larga, redondeada a tramos de ``patch``
    pasos, y ese relleno mueve el pronóstico de las cortas (1,3 % de su desviación típica con una
    ocho veces más larga). Las que ocupan los mismos tramos no necesitan más relleno que solas.
    """
    groups = {}
    for i, (y, _, _) in enumerate(items):
        known = ~np.isnan(y).all(axis=0)               # la biblioteca quita los huecos del principio
        steps = y.shape[1] - int(np.argmax(known))
        groups.setdefault((min(-(-steps // patch) * patch, longest), len(y)), []).append(i)
    return list(groups.values())


class TimesFM3(SeriesAdapter):
    OPTIONS = {"use_symmetric_averaging": bool, "use_znorm": bool, "make_positive": bool}

    def load(self, folder, delta, options, part, device, ctx):
        from timesfm3 import TimesFM3Forecaster
        self._no_delta(delta)
        forecaster = TimesFM3Forecaster.from_pretrained(folder, device=device,
                                                        local_files_only=True)
        return Loaded(forecaster.model, device, forecaster)

    def predict(self, model, params, arrays, ctx):
        items, levels = self.items(params, arrays), self.levels(params)
        names = params.get("past") or []
        future = params.get("future") or []
        only_past = [i for i, n in enumerate(names) if n not in future]
        both = [names.index(n) for n in future]
        known = list(model.extra.config.quantiles)
        self.warn_levels(levels, known, ctx)
        out, options, done = [None] * len(items), self.options(params), 0
        for group in alike(items, model.extra.config.input_patch_length,
                           model.extra.global_context):
            ctx.progress("Computing…", done, len(items))
            some = [items[i] for i in group]
            for i, o in zip(group, model.extra.predict_batch(
                    contexts=[y for y, _, _ in some], horizon=params["horizon"],
                    past_only_covariates=[p[only_past] if only_past else None
                                          for _, p, _ in some],
                    past_future_covariates=[np.concatenate([p[both], f], axis=1) if both else None
                                            for _, p, f in some],
                    return_quantiles=True, **options)):
                out[i] = o
            done += len(group)
        quantiles, point = [], []
        for (y, _, _), o in zip(items, out):
            shape = (len(y), params["horizon"])
            q = np.asarray(o.quantiles, dtype=float).reshape(shape + (len(known),))
            quantiles.append(np.stack([[np.interp(levels, known, step) for step in v]
                                       for v in q]))
            point.append(np.asarray(o.forecast, dtype=float).reshape(shape))
        return self.result(levels, quantiles, point)
