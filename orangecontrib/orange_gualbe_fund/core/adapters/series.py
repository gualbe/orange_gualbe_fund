# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Lo común a los modelos de series temporales."""
import numpy as np

from .base import Adapter, ModelError, finite

MIN_STEPS = 3
DEFAULT_LEVELS = (.1, .5, .9)


class SeriesAdapter(Adapter):
    data = "series"

    @staticmethod
    def items(params, arrays):
        """``[(objetivo, covariables pasadas, covariables futuras)]``, comprobadas."""
        h, out = params["horizon"], []
        past_names, future_names = params.get("past") or [], params.get("future") or []
        if type(h) is not int or h < 1:
            raise ModelError("The horizon must be at least 1.")
        if not set(future_names) <= set(past_names):
            raise ModelError("The past values of a future covariate are missing.")
        for i in range(params["series"]):
            y = np.atleast_2d(arrays["target/%d" % i]).astype(np.float32)
            if y.shape[1] < MIN_STEPS:
                raise ModelError("Series {} is too short: it needs at least {} steps.", i + 1,
                                 MIN_STEPS)
            if np.isinf(y).any() or np.isnan(y).all(axis=1).any():
                raise ModelError("Series {} has no valid values.", i + 1)
            past = arrays.get("past/%d" % i)
            future = arrays.get("future/%d" % i)
            for a, names, steps in ((past, past_names, y.shape[1]), (future, future_names, h)):
                if (a is None) != (not names) or a is not None \
                        and a.shape != (len(names), steps):
                    raise ModelError("The covariates of series {} do not match it.", i + 1)
            out.append((y, past, future))
        return out

    @staticmethod
    def levels(params):
        levels = [float(q) for q in params.get("quantiles") or DEFAULT_LEVELS]
        if any(not 0 < q < 1 for q in levels):
            raise ModelError("The quantiles must be between 0 and 1.")
        return levels

    @staticmethod
    def result(levels, quantiles, point):
        """Una fila por variable de cada serie, en orden."""
        return {"quantiles": levels}, {
            "quantiles": finite(np.concatenate(quantiles).astype(np.float64)),
            "prediction": finite(np.concatenate(point).astype(np.float64))}

    @staticmethod
    def warn_levels(levels, known, ctx):
        if min(levels) < min(known) or max(levels) > max(known):
            ctx.warn("This model was trained with quantiles from {} to {}: those outside use the "
                     "nearest one.", min(known), max(known))
