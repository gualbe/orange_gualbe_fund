# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Lo común de los adaptadores, sin motor: probabilidades de tablas y de imágenes."""
from _util import carpeta, check, fin, lanza

import contextlib
import os
import sys
import types
import warnings

import numpy as np
from sklearn.metrics import log_loss

from orangecontrib.orange_gualbe_fund import api, i18n
from orangecontrib.orange_gualbe_fund.core.adapters.base import probabilities
from orangecontrib.orange_gualbe_fund.core.adapters.image import ImageAdapter
from orangecontrib.orange_gualbe_fund.core.adapters.table import TableAdapter
from orangecontrib.orange_gualbe_fund.core.adapters.timesfm3 import alike

rng = np.random.default_rng(0)


def softmax32(n, clases):
    """Probabilidades de 32 bits, como las que salen de un modelo."""
    e = np.exp(rng.normal(size=(n, clases)).astype(np.float32) * 3)
    return e / e.sum(1, keepdims=True)


def avisos(y, p, clases):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        log_loss(y, p, labels=list(range(clases)))
    return [str(x.message) for x in w]


class Tabla(TableAdapter):
    sale = None

    def classify(self, model, x, y, new, params, options):
        return self.sale


def tabla(sale, clases=3, presentes=3):
    a = Tabla()
    a.sale = sale
    arrays = {"X_train": rng.normal(size=(30, 2)), "y_train": np.arange(30) % presentes,
              "X_test": rng.normal(size=(len(sale), 2))}
    return a.predict(None, {"task": "classification", "classes": clases}, arrays, None)[1]["proba"]


bruto = softmax32(500, 3)
y = rng.integers(0, 3, 500)
check(avisos(y, bruto.astype(float), 3) != [], "sin normalizar, scikit-learn avisa")
p = tabla(bruto)
check(p.dtype == np.float64 and abs(p.sum(1) - 1).max() < 1e-15 and avisos(y, p, 3) == [],
      "tablas: suman 1 en 64 bits y scikit-learn no avisa")
check(abs(p - bruto).max() < 1e-6, "sin cambiar las probabilidades")
p = tabla(softmax32(50, 2), 3, 2)
check((p[:, 2] == 0).all() and abs(p.sum(1) - 1).max() < 1e-15,
      "una clase sin filas de entrenamiento sigue a 0")
lanza(api.ModelError, lambda: tabla(bruto * 1.0001), "un resultado malo sigue siendo un error",
      "add up")
una = bruto.copy()
una[7] *= .5
lanza(api.ModelError, lambda: tabla(una), "aunque sea en una sola fila", "add up")
lanza(api.ModelError, lambda: probabilities([[1.5, -.5]]), "probabilidades negativas", "add up")
lanza(api.ModelError, lambda: tabla(bruto * np.nan), "NaN", "not numbers")
lanza(api.ModelError, lambda: probabilities(np.zeros((2, 3))), "todo ceros", "add up")


# -- TimesFM: qué series se pueden calcular juntas ------------------------------------------
serie = lambda n, huecos=0, variables=1: (np.r_[[np.nan] * huecos, np.ones(n)][None].repeat(
    variables, 0), None, None)
check(alike([serie(120), serie(100), serie(200), serie(97), serie(60, 150), serie(9000),
             serie(9999), serie(120, variables=2)], 32, 1024)
      == [[0, 1, 3], [2], [4], [5, 6], [7]], "juntas, solo las que no necesitan más relleno")


# -- imágenes, con un PyTorch de mentira para esta parte ------------------------------------
class Tensor(np.ndarray):
    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def imagenes(sale, rompe=()):
    fotos = {"image/%d" % i: np.zeros((4, 4, 1 if i in rompe else 3), np.uint8)
             for i in range(len(sale) + len(rompe))}
    quedan = iter(np.split(sale, range(1, len(sale))))
    work = lambda ims: {"proba": np.concatenate([next(quedan) for _ in ims]).view(Tensor)}
    ctx = types.SimpleNamespace(progress=lambda *a: None)
    return ImageAdapter().run(None, {"options": {"batch_size": 7}}, fotos, ctx, work)


antes = sys.modules.get("torch")
sys.modules["torch"] = types.SimpleNamespace(inference_mode=contextlib.nullcontext)
try:
    data, out = imagenes(softmax32(20, 1000), rompe=(3,))
    p, bien = out["proba"], np.arange(21) != 3
    check(p.dtype == np.float64 and abs(p[bien].sum(1) - 1).max() < 1e-14,
          "imágenes: 1000 clases que suman 1")
    check(np.isnan(p[3]).all() and [f[0] for f in data["failures"]] == [3],
          "una imagen rota sigue con NaN y su causa")
    check(data["failures"][0][1].startswith("The image is damaged"), "con su causa traducible")
    from orangecontrib.orange_gualbe_fund.core.adapters.image import why_not
    d = carpeta()
    for nombre, contenido, texto in (("a.jpg", b"hola", "not an image"), ("b.heic", b"x", "HEIC"),
                                     ("no hay.png", None, "does not exist")):
        ruta = os.path.join(d, nombre)
        if contenido:
            with open(ruta, "wb") as f:
                f.write(contenido)
        try:
            ImageAdapter._open(ruta)
        except Exception as e:  # pylint: disable=broad-except
            check(texto in why_not(ruta, e)[0], "%s: %s" % (nombre, why_not(ruta, e)[0]))
    try:
        ImageAdapter().run(None, {"paths": [os.path.join(d, "a.jpg")]}, {},
                           types.SimpleNamespace(progress=lambda *a: None), None)
    except api.ModelError as e:
        i18n.set_language("es", persist=False)
        check(e.text() == "No se puede abrir ninguna de las imágenes: No es una imagen, o su "
              "formato no se admite.", "un mensaje dentro de otro, los dos traducidos")
        i18n.set_language("en", persist=False)
    lanza(api.ModelError, lambda: imagenes(softmax32(5, 3) * .9), "imágenes: un resultado malo",
          "add up")
finally:
    if antes is None:
        del sys.modules["torch"]
    else:
        sys.modules["torch"] = antes
fin()
