# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Los modelos fundacionales como ``Learner`` y ``Model`` de Orange.

Llevan la referencia a una versión, nunca sus pesos: se pueden copiar, guardar en un fichero y
usar en Test & Score desde varios hilos.

* Tablas: el modelo aprende de los datos al predecir, así que «entrenar» es quedarse con ellos.
* Imágenes: el modelo las convierte en números y encima se ajusta un modelo lineal.
"""
import os

import numpy as np

from Orange.base import Learner, Model

from . import images, known, runtime
from .core.adapters.base import ModelError
from .core.catalog import CLASSIFICATION, IMAGE, REGRESSION, TABLE
from .core.reference import ModelRef
from .i18n import msg_text

FORMAT = 1


def dense(x):
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float64)


def task_of(domain):
    return CLASSIFICATION if domain.class_var.is_discrete else REGRESSION


def _known(data):
    """Los datos con objetivo conocido, que son los que enseñan algo."""
    ok = ~np.isnan(data.Y.astype(float).ravel())
    return data if ok.all() else data[ok]


class _Reference:
    """Guardar y recuperar la referencia al modelo sin depender de cómo es la clase por dentro, y
    sin rutas."""

    def __getstate__(self):
        parent = getattr(super(), "__getstate__", None)
        state = dict(parent() if parent is not None else self.__dict__)
        state = images.without_origin(state)
        state["ref"] = self.ref.to_dict()
        state["fund_format"] = FORMAT
        return state

    def __setstate__(self, state):
        state = dict(state)
        if state.pop("fund_format", None) != FORMAT:
            raise ModelError("This model needs a newer version of the add-on.")
        state["ref"] = ModelRef.from_dict(state["ref"])
        if state["ref"] is None:
            raise ModelError("The description of the model is damaged.")
        self.__dict__.update(state)


class FoundationLearner(_Reference, Learner):
    """Clasifica o predice valores con un modelo fundacional (``ref``)."""

    def __init__(self, ref, device="auto", image_column="", preprocessors=None):
        super().__init__(preprocessors)
        self.ref, self.device, self.image_column = ref, device, image_column
        self.name = ref.name

    def __deepcopy__(self, memo):                    # Test & Score Pro lo copia
        out = type(self)(self.ref, self.device, self.image_column, self.preprocessors)
        out.name = self.name
        return out

    def incompatibility_reason(self, domain):
        problem = self.problem(domain)
        return None if problem is None else msg_text(problem)

    def problem(self, domain):
        """``ModelError`` si no se puede aprender de datos con estas columnas, o ``None``."""
        if domain.class_var is None:
            return ModelError("The data has several targets: choose one with Select Columns."
                              if domain.class_vars else
                              "The data has no target: choose one with Select Columns.")
        if self.ref.data == IMAGE:
            if not self.ref.embeds:
                return ModelError("{} does not give a representation of the images.",
                                  self.ref.name)
            if not images.image_variables(domain):
                return ModelError("The data has no column with images.")
        elif self.ref.data == TABLE:
            if not domain.attributes:
                return ModelError("The data has no features.")
            if task_of(domain) not in self.ref.tasks:
                return ModelError("{} cannot do this task.", self.ref.name)
        else:
            return ModelError("{} is a model for time series: use it in Foundation Forecaster.",
                              self.ref.name)
        return None

    def fit_storage(self, data):
        problem = self.problem(data.domain)
        if problem is not None:
            raise problem
        known = _known(data)
        if len(known) < 2:
            raise ModelError("The model needs at least two rows with a known target.")
        if self.ref.data == IMAGE:
            return self._fit_images(known)
        return TableModel(self.ref, self.device, known)

    def _fit_images(self, data):
        var = images.find_variable(data, self.image_column) or images.image_variables(
            data.domain)[0]
        files = images.paths(data, var)
        x, failures = images.embed(self.ref, files, self.device)
        if failures:
            raise ModelError("{} images cannot be used: {}. Remove them, for example with "
                             "Foundation Embeddings.", len(failures),
                             images.explain(files, failures))
        y = data.Y.astype(float).ravel()
        n = len(data.domain.class_var.values) if data.domain.class_var.is_discrete else 0
        return ImageModel(self.ref, self.device, data.domain, var.name, Head.fit(x, y, n))


class _FoundationModel(_Reference, Model):
    def __init__(self, ref, device, domain):
        super().__init__(domain, domain)
        self.ref, self.device = ref, device

    def _look(self, data, found):
        """Falla si el modelo ya aprendió de las filas cuyo objetivo se conoce: quien las predice es
        para medirlo (Test & Score, Predictions…), y no enseña avisos. ``found(filas)``."""
        y = np.asarray(getattr(data, "Y", np.zeros((0, 1))), dtype=float)
        if y.size:
            some = np.flatnonzero(np.isfinite(y.reshape(len(y), -1)).all(axis=1))
            if len(some):
                known.refuse(self.ref, found(some))

    def backmap_value(self, value, mapped_probs, n_values, backmappers):
        """Orange cambia lo que no se sabe por una clase cualquiera: aquí se queda sin saber."""
        unknown = np.isnan(np.asarray(value, dtype=float))
        out = super().backmap_value(value, mapped_probs, n_values, backmappers)
        if unknown.any():
            out = np.array(out, dtype=float)
            out[unknown] = np.nan
        return out


class TableModel(_FoundationModel):
    """Lleva dentro los datos de los que aprende: el modelo los relee en cada predicción."""

    def __init__(self, ref, device, data):
        super().__init__(ref, device, data.domain)
        self.x, self.y = dense(data.X), data.Y.astype(float).ravel()

    def predict_storage(self, data):
        x = data.X if hasattr(data, "X") else np.atleast_2d(data.x)
        self._look(data, lambda some: known.of_table(self.ref, self.domain.attributes,
                                                     dense(x)[some]))
        return self.predict(x)

    def predict(self, X):
        domain, new = self.domain, dense(X)
        target = domain.class_var
        n = len(target.values) if target.is_discrete else None
        if not len(new):
            return (np.zeros(0), np.zeros((0, n))) if n else np.zeros(0)
        runtime.require(self.ref)
        answer = runtime.models().predict_table(
            self.ref.version, self.x, self.y, new, task_of(domain), classes=n,
            categorical=[i for i, a in enumerate(domain.attributes) if a.is_discrete],
            device=self.device, **runtime.hooks())
        runtime.tell(answer.warnings)
        if n:
            proba = answer.arrays["proba"]
            return proba.argmax(axis=1).astype(float), proba
        return answer.arrays["prediction"]


class ImageModel(_FoundationModel):
    def __init__(self, ref, device, domain, column, head):
        super().__init__(ref, device, domain)
        self.column, self.head = column, head

    def data_to_model_domain(self, data, progress_callback=None):
        return data                               # de los datos solo hace falta la columna

    def predict_storage(self, data):
        from Orange.data import Instance, Table
        if isinstance(data, Instance):
            data = Table.from_list(data.domain, [data])
        var = images.find_variable(data, self.column) or images.find_variable(data)
        if var is None:
            raise ModelError("The data has no column with images.")
        files = images.paths(data, var)
        self._look(data, lambda some: known.of_images(
            self.ref, [files[i] for i in some if files[i] and os.path.isfile(files[i])]))
        x, _ = images.embed(self.ref, files, self.device)
        if not x.shape[1]:                        # ninguna se puede abrir
            x = np.full((len(x), len(self.head.mean)), np.nan)
        return self.head.predict(x)

    def predict(self, X):
        raise ModelError("The data has no column with images.")


class Head:
    """Modelo lineal sobre la representación, guardado como números: se abre en cualquier versión
    de scikit-learn. Una fila sin representación se queda sin predicción (NaN)."""

    def __init__(self, mean, scale, weights, bias, classes, n):
        self.mean, self.scale, self.weights, self.bias = mean, scale, weights, bias
        self.classes, self.n = classes, n         # n = 0: valores

    @classmethod
    def fit(cls, x, y, n):
        from sklearn.linear_model import LogisticRegression, RidgeCV
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale = np.where(scale > 1e-9, scale, 1.)
        z = (x - mean) / scale
        if not n:
            est = RidgeCV(np.logspace(0, 6, 13)).fit(z, y)
            return cls(mean, scale, est.coef_.reshape(1, -1), np.array([est.intercept_]), None, 0)
        classes = np.unique(y).astype(int)
        if len(classes) == 1:
            return cls(mean, scale, np.zeros((1, x.shape[1])), np.zeros(1), classes, n)
        est = LogisticRegression(C=.05, max_iter=2000).fit(z, y)
        return cls(mean, scale, est.coef_, est.intercept_, classes, n)

    def predict(self, x):
        z = (x - self.mean) / self.scale @ self.weights.T + self.bias
        if not self.n:
            return z.ravel()
        if len(self.classes) == 2:
            z = np.hstack([np.zeros_like(z), z])
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        out = np.zeros((len(x), self.n))
        out[:, self.classes] = p / p.sum(axis=1, keepdims=True)
        unknown = np.isnan(x).any(axis=1)
        out[unknown] = np.nan
        best = np.where(unknown, np.nan, np.nan_to_num(out).argmax(axis=1))
        return best, out
