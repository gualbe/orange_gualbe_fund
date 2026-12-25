# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Lo común a todos los adaptadores.

Matrices de cada tipo de datos:

* tablas: ``X_train``, ``y_train`` (la clase, como índice), ``X_test``;
* series: ``target/i`` (variables × pasos) y, si las hay, ``past/i`` y ``future/i``;
* imágenes: ``image/i`` (alto × ancho × 3, uint8), o sus rutas en ``params["paths"]``.
"""
from dataclasses import dataclass

from ...i18n import LocalizedError, LocalizedMessage


class ModelError(LocalizedError):
    """El modelo no puede hacer lo que se le pide (el mensaje dice por qué)."""


@dataclass
class Loaded:
    """Un modelo cargado: ``module`` es la red, y ``extra``, lo que la acompaña."""
    module: object
    device: str
    extra: object = None


@dataclass(frozen=True)
class Sizes:
    """Tamaño de un problema, para compararlo con los límites antes de empezar."""
    rows: int = None
    columns: int = None
    classes: int = None
    context: int = None
    horizon: int = None


_ROWS = "This model works best with at least {} rows, and there are {}."
_LIMITS = {
    "max_rows": ("rows", "This model works best with up to {} rows, and there are {}."),
    "max_columns": ("columns", "This model works best with up to {} columns, and there are {}."),
    "max_classes": ("classes", "This model works with up to {} classes, and there are {}."),
    "max_context": ("context", "This model only looks at the last {} steps, and there are {}."),
    "max_horizon": ("horizon", "This model works best with horizons of up to {} steps, and {} "
                               "are asked for.")}


def check_limits(adapter, limits, sizes):
    """Avisos de lo que se sale de lo recomendado. Falla con lo que el modelo no admite."""
    out = []
    for key, (what, text) in _LIMITS.items():
        limit, value = limits.get(key), getattr(sizes, what)
        if limit is not None and value is not None and value > limit:
            if key in adapter.HARD:
                raise ModelError(text, limit, value)
            out.append(LocalizedMessage(text, limit, value))
    if sizes.rows is not None and sizes.rows < limits.get("min_rows", 0):
        out.append(LocalizedMessage(_ROWS, limits["min_rows"], sizes.rows))
    return out


class Adapter:
    """Interfaz de una familia de modelos."""
    data = ""                     # table, series o image
    can = ("predict",)            # predict, embed, fit
    HARD = ()                     # límites que no se pueden pasar
    OPTIONS = {}                  # opciones que se pueden cambiar: nombre -> tipo

    # -- en Orange y en el motor ---------------------------------------------------------

    def part(self, params):
        """Qué ficheros de la versión hacen falta: los que empiezan así ("": todos)."""
        return ""

    def needs(self, part, name, names):
        """Si el fichero ``name``, de todos los de la versión, hace falta para ``part``."""
        return name.startswith(part)

    def can_use(self, gpu, options):
        """Si el modelo funciona en esa GPU (``mps`` o ``cuda``)."""
        return True

    def wants_gpu(self, gpu, options, params, arrays):
        """Si con estos datos compensa la GPU (``mps`` o ``cuda``)."""
        return True

    # -- solo en el motor ----------------------------------------------------------------

    def load(self, folder, delta, options, part, device, ctx):
        """``Loaded`` desde una carpeta con los ficheros. ``delta``: carpeta con el ajuste."""
        raise NotImplementedError

    def obtain(self, params, ctx):
        """Consigue los pesos con la biblioteca de sus autores, para los que lo exigen."""
        raise self._cannot()

    def predict(self, model, params, arrays, ctx):
        """``(datos, matrices)`` de una predicción."""
        raise self._cannot()

    def embed(self, model, params, arrays, ctx):
        """``(datos, {"embedding": filas × dimensiones})``."""
        raise self._cannot()

    def create(self, config, part, device):
        """``Loaded`` de un modelo nuevo, sin entrenar, con la configuración de un diseño."""
        raise self._cannot()

    def fit(self, model, delta, recipe, params, arrays, ctx):
        """Prepara un entrenamiento (``training.run``): ``(problema, guardar)``.

        ``delta``: carpeta con el ajuste del que se sigue. ``guardar(carpeta)`` deja los ficheros
        de la versión: solo el ajuste o, si es un modelo propio, el modelo entero.
        """
        raise self._cannot()

    @staticmethod
    def _cannot():
        return ModelError("This model cannot do that.")

    @staticmethod
    def _no_delta(delta):
        if delta is not None:
            raise ModelError("This model cannot be adjusted.")

    def options(self, params):
        """Las opciones pedidas, comprobadas: una que no existe es un error, no se ignora."""
        out = {}
        for name, value in (params.get("options") or {}).items():
            kind = self.OPTIONS.get(name)
            if kind is None or isinstance(value, bool) != (kind is bool) \
                    or not isinstance(value, (int, float) if kind is float else kind):
                raise ModelError("The option {} is not valid for this model.", name)
            out[name] = kind(value)
        return out


def finite(a):
    """Un resultado sin sentido es un fallo, no una predicción."""
    import numpy as np
    if not np.isfinite(a).all():
        raise ModelError("The model returned predictions that are not numbers.")
    return a


ROUNDING = 1e-5               # con los modelos reales, las filas suman 1 ± 3e-7 como mucho


def probabilities(p):
    """Probabilidades por filas, sumando 1 en float64.

    Los modelos calculan en 32 bits y scikit-learn avisa de ese redondeo. Solo se quita el
    redondeo: unas filas que de verdad no suman 1 son un fallo, y no se disimula.
    """
    import numpy as np
    p = finite(np.asarray(p, dtype=np.float64))
    total = p.sum(axis=1, keepdims=True)
    if (p < 0).any() or (abs(total - 1) > ROUNDING).any():
        raise ModelError("The model returned probabilities that do not add up to 1.")
    return p / total


def batches(n, size):
    return [(i, min(i + size, n)) for i in range(0, n, size)]
