# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Chronos-2 y Chronos-3, de Amazon (biblioteca ``chronos-forecasting``)."""
import numpy as np

from .base import Loaded, finite
from .series import SeriesAdapter

SMALL = 20000                 # valores: por debajo no compensa la GPU


class Chronos(SeriesAdapter):
    can = ("predict", "embed", "fit")
    OPTIONS = {"batch_size": int, "context_length": int, "cross_learning": bool}

    def can_use(self, gpu, options):
        # la biblioteca de Chronos-3 usa float64, que la GPU de Apple no tiene
        return gpu != "mps" or options.get("generation") == 2

    def wants_gpu(self, gpu, options, params, arrays):
        return sum(a.size for n, a in arrays.items()) > SMALL

    def load(self, folder, delta, options, part, device, ctx):
        from chronos import BaseChronosPipeline
        self._no_delta(delta)
        pipeline = BaseChronosPipeline.from_pretrained(folder, device_map=device,
                                                       local_files_only=True)
        return Loaded(pipeline.model, device, pipeline)

    def _inputs(self, params, arrays):
        past_names, future_names = params.get("past") or [], params.get("future") or []
        out = []
        for y, past, future in self.items(params, arrays):
            item = {"target": y}
            if past is not None:
                item["past_covariates"] = dict(zip(past_names, past.astype(np.float32)))
            if future is not None:
                item["future_covariates"] = dict(zip(future_names, future.astype(np.float32)))
            out.append(item if past_names else y)
        return out

    def predict(self, model, params, arrays, ctx):
        """Cada serie por separado, salvo que se pida ``cross_learning``: la biblioteca de
        Chronos-3 las mezcla por defecto, y el pronóstico de una cambia con las que la acompañan.
        """
        levels, pipeline = self.levels(params), model.extra
        options = {"cross_learning": False, **self.options(params)}
        self.warn_levels(levels, pipeline.quantiles, ctx)
        q, point = pipeline.predict_quantiles(
            self._inputs(params, arrays), prediction_length=params["horizon"],
            quantile_levels=levels, **options)
        return self.result(levels, [np.asarray(v) for v in q], [np.asarray(v) for v in point])

    def embed(self, model, params, arrays, ctx):
        """Media de los tramos de cada variable, sin contar los del relleno de las series cortas."""
        options = {k: v for k, v in self.options(params).items() if k != "cross_learning"}
        series = [y for y, _, _ in self.items(dict(params, horizon=1), arrays)]
        pipeline = model.extra
        size = pipeline.model.chronos_config.input_patch_size
        longest = min(options.get("context_length") or pipeline.model_context_length,
                      pipeline.model_context_length)
        out = []
        for y, tokens in zip(series, pipeline.embed(series, **options)[0]):
            own = -(-min(y.shape[1], longest) // size)
            # los dos últimos no son de la serie: uno de registro y otro del futuro
            out.append(tokens.float().cpu().numpy()[:, :-2][:, -own:].mean(1))
        return {}, {"embedding": finite(np.concatenate(out))}
