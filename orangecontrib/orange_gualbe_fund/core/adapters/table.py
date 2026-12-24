# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Lo común a los modelos de tablas, que aprenden de las filas de entrenamiento al predecir."""
import numpy as np

from .base import Adapter, ModelError, finite, probabilities

SMALL = 30000                 # casillas: por debajo, el procesador gana a la GPU (fase 0)


class TableAdapter(Adapter):
    data = "table"

    def part(self, params):
        return {"classification": "classifier", "regression": "regressor"}[params["task"]]

    def wants_gpu(self, gpu, options, params, arrays):
        a, b = arrays["X_train"], arrays["X_test"]
        return (len(a) + len(b)) * a.shape[1] > SMALL

    def predict(self, model, params, arrays, ctx):
        """Clasificación: ``proba`` (una columna por clase declarada). Regresión:
        ``prediction`` y, si se piden y el modelo los da, ``quantiles``."""
        x, y, new = arrays["X_train"], arrays["y_train"], arrays["X_test"]
        if x.ndim != 2 or new.ndim != 2 or x.shape[1] != new.shape[1] or len(x) != len(y):
            raise ModelError("The training and test data do not match.")
        if not x.shape[1]:
            raise ModelError("The data has no features.")
        if len(x) < 2 or not np.isfinite(y).all():
            raise ModelError("The model needs at least two rows with a known target.")
        options = self.options(params)
        if params["task"] == "classification":
            n = params["classes"]
            y = y.astype(np.int64)
            present = np.unique(y)
            if present[0] < 0 or present[-1] >= n:
                raise ModelError("The training and test data do not match.")
            out = np.zeros((len(new), n))
            if len(present) == 1:
                ctx.warn("The training data has only one class, so it is always predicted.")
                out[:, present[0]] = 1
            elif len(new):
                # una clase sin filas de entrenamiento se queda con probabilidad 0
                out[:, present] = probabilities(
                    self.classify(model, x, y, new, params, options))
            return {}, {"proba": out}
        levels = [float(q) for q in params.get("quantiles") or ()]
        if any(not 0 < q < 1 for q in levels):
            raise ModelError("The quantiles must be between 0 and 1.")
        if not len(new):
            return {}, {"prediction": np.zeros(0), "quantiles": np.zeros((0, len(levels)))}
        mean, q = self.regress(model, x, y.astype(float), new, levels, params, options)
        out = {"prediction": finite(np.asarray(mean, dtype=float).reshape(-1))}
        if levels and q is None:
            ctx.warn("This model does not give prediction intervals.")
        elif levels:
            out["quantiles"] = finite(np.asarray(q, dtype=float).reshape(len(new), len(levels)))
        return {}, out

    def classify(self, model, x, y, new, params, options):
        """Probabilidades de las clases presentes en ``y``, en orden."""
        raise NotImplementedError

    def regress(self, model, x, y, new, levels, params, options):
        """``(media, cuantiles o None)``."""
        raise NotImplementedError
