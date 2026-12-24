# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""De la representación de unas imágenes a un mapa plano, y si junta las de la misma clase."""
from dataclasses import dataclass

import numpy as np

from .core.cancel import check

PCA, TSNE = "pca", "tsne"
MIN_TSNE = 10
SAMPLE = 2000


@dataclass
class Layout:
    points: np.ndarray            # imágenes × 2
    method: str                   # el usado, que con pocas imágenes no es el pedido
    kept: float                   # parte de las diferencias que se ven en el plano (PCA)
    sample: np.ndarray            # unas cuantas imágenes…
    nearest: np.ndarray           # …y la más parecida a cada una de ellas, entre las mismas


def components(matrix, count):
    """``(coordenadas, parte de la varianza de cada una)``, siempre con el mismo signo."""
    x = np.asarray(matrix, dtype=float)
    x = x - x.mean(axis=0)
    if len(x) < x.shape[1]:
        u, s, _ = np.linalg.svd(x, full_matrices=False)
        out, power = u * s, s ** 2
    else:
        power, v = np.linalg.eigh(x.T @ x)
        power, v = np.clip(power[::-1], 0, None), v[:, ::-1]
        out = x @ v[:, :count]
    out = out[:, :count]
    if out.shape[1] < count:
        out = np.column_stack([out, np.zeros((len(x), count - out.shape[1]))])
    big = out[np.abs(out).argmax(axis=0), np.arange(count)]
    total = power.sum()
    share = np.r_[power, np.zeros(count)][:count] / total if total > 1e-12 else np.zeros(count)
    return out * np.where(big < 0, -1, 1), share


def layout(matrix, method=PCA, progress=None, should_stop=None):
    check(should_stop)
    n = len(matrix)
    points, share = components(matrix, 2)
    if method == TSNE and n >= MIN_TSNE and share.sum() > 0:
        points = _tsne(matrix, progress, should_stop)
    else:
        method = PCA
    check(should_stop)
    sample = np.arange(n) if n <= SAMPLE else np.sort(
        np.random.default_rng(0).choice(n, SAMPLE, replace=False))
    return Layout(points, method, float(share.sum()), sample, _nearest(np.asarray(matrix)[sample]))


def _tsne(matrix, progress, should_stop):
    from openTSNE import TSNE as Tsne
    n, turns = len(matrix), 750
    x = components(matrix, min(50, n - 1, matrix.shape[1]))[0]
    seen = [0]

    def turn(*_):
        check(should_stop)
        seen[0] += 10
        if progress is not None:
            progress("Drawing the map…", min(seen[0], turns), turns)
    return np.asarray(Tsne(perplexity=min(30, (n - 1) / 3), random_state=0, callbacks=turn,
                           callbacks_every_iters=10).fit(x))


def _nearest(x):
    """La imagen más parecida a cada una, por el ángulo entre sus representaciones."""
    if len(x) < 2:
        return np.zeros(0, dtype=int)
    size = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.where(size > 0, size, 1)
    like = x @ x.T
    np.fill_diagonal(like, -np.inf)
    return like.argmax(axis=1)


def agreement(found, classes):
    """``(parte de las imágenes cuya más parecida es de su clase, la que saldría al azar)``, o
    ``None`` si no hay clases que comparar."""
    if not len(found.nearest):
        return None
    y = np.asarray(classes, dtype=float)[found.sample]
    ok = ~np.isnan(y) & ~np.isnan(y[found.nearest])
    _, counts = np.unique(y[~np.isnan(y)], return_counts=True)
    n = counts.sum()
    if not ok.any() or len(counts) < 2:
        return None
    return (float((y == y[found.nearest])[ok].mean()),
            float((counts * (counts - 1)).sum() / (n * (n - 1))))
