# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Entrenar modelos de imágenes con etiquetas: ajustar uno descargado, o uno propio pequeño.

Encima de la representación va una capa que predice el objetivo. Solo sirve para enseñar al modelo:
no se guarda, porque Foundation Learner pone la suya con los datos que recibe.
"""
import numpy as np

from .base import ModelError
from .image import why_not
from .tuning import Problem, seeded

CACHE = 3 << 30               # bytes de imágenes ya reducidas que se guardan en memoria


class Pictures:
    """Las imágenes, reducidas como las quiere el modelo y guardadas en 8 bits."""

    def __init__(self, adapter, model, paths, ctx, room=CACHE):
        self.adapter, self.model, self.paths = adapter, model, paths
        self.mean, self.std = (np.asarray(v, dtype="f4").reshape(3, 1, 1)
                               for v in adapter.colours(model))
        self.kept = None
        for i in range(len(paths)):
            ctx.progress("Reading the images…", i, len(paths))
            one = self._read(i)
            if self.kept is None:
                if one.nbytes * len(paths) > room:       # no caben: se leen cada vez
                    return
                self.kept = np.empty((len(paths), *one.shape), dtype="u1")
            self.kept[i] = one

    def _read(self, i):
        try:
            image = self.adapter._open(self.paths[i])    # pylint: disable=protected-access
            x = self.adapter.pixels(self.model, [image])[0].cpu().numpy()
        except Exception as e:  # pylint: disable=broad-except
            from ...i18n import LocalizedMessage
            text, fmt = why_not(self.paths[i], e)
            raise ModelError("{} images cannot be used: {}.", 1,
                             LocalizedMessage(text, *fmt)) from e
        return np.clip(np.rint((x * self.std + self.mean) * 255), 0, 255).astype("u1")

    def get(self, rows):
        if self.kept is not None:
            return self.kept[rows]
        return np.stack([self._read(i) for i in rows])


class ImageProblem(Problem):
    def __init__(self, adapter, model, names, recipe, params, arrays, ctx, scratch=False):
        import torch
        self.starts_trained = not scratch
        self.adapter, self.model, self.classes = adapter, model, params.get("classes")
        self.y, self.vy = np.asarray(arrays["y"], float), np.asarray(arrays["y_val"], float)
        paths = list(params["paths"]) + list(params["paths_val"])
        self.pictures = Pictures(adapter, model, paths, ctx)
        self.n = len(self.y)
        if not self.classes:                             # la escala, solo con lo de entrenar
            self.centre, self.scale = self.y.mean(), self.y.std()
            if not self.scale > 0:
                raise ModelError("The target is the same in all the rows: there is nothing to "
                                 "predict.")
        for p in model.module.parameters():
            p.requires_grad_(False)
        # al aprender, la normalización no puede con una sola imagen reducida a un punto (lado 32)
        model.module.eval()
        size = self._features(np.arange(1)).shape[1]
        both = torch.nn.Module()
        both.body = model.module
        both.top = torch.nn.Linear(size, self.classes or 1).to(model.device)
        torch.manual_seed(recipe["seed"])
        torch.nn.init.normal_(both.top.weight, std=.01)
        torch.nn.init.zeros_(both.top.bias)
        self.shift = np.zeros(size, "f4"), np.ones(size, "f4")
        if not scratch:
            self._start(both.top, ctx)
        self.shift = tuple(torch.from_numpy(v).to(model.device) for v in self.shift)
        super().__init__(both, ["body." + n for n in names] + ["top.weight", "top.bias"], recipe,
                         model.device, buffers=scratch)
        self.scratch = scratch

    def _tensor(self, pixels):
        import torch
        x = (pixels.astype("f4") / 255 - self.pictures.mean) / self.pictures.std
        return torch.from_numpy(x).to(self.model.device)

    def _features(self, rows, grad=False, pixels=None):
        import torch
        x = self._tensor(self.pictures.get(rows) if pixels is None else pixels)
        with torch.set_grad_enabled(grad):
            return self.adapter.features(self.model, x).float()

    def _start(self, top, ctx):
        """La capa de encima empieza como la de Foundation Learner: así el paso 0 es el modelo
        sin ajustar, y todo lo que se gane es del ajuste."""
        import torch
        from sklearn.linear_model import LogisticRegression, Ridge
        self.model.module.eval()
        x = []
        for a in range(0, self.n, 64):
            ctx.progress("Computing…", a, self.n)
            x.append(self._features(np.arange(a, min(a + 64, self.n))).cpu().numpy())
        x = np.concatenate(x)
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale = np.where(scale > 1e-9, scale, 1.)
        self.shift = mean.astype("f4"), scale.astype("f4")
        z = (x - mean) / scale
        if not self.classes:
            est = Ridge(100.).fit(z, (self.y - self.centre) / self.scale)
            w, b = est.coef_.reshape(1, -1), np.array([est.intercept_])
        else:
            w = np.zeros((self.classes, x.shape[1]))
            b = np.full(self.classes, -10.)              # una clase sin imágenes: casi imposible
            there = np.unique(self.y).astype(int)
            if len(there) > 1:
                est = LogisticRegression(C=.05, max_iter=2000).fit(z, self.y)
                coef, bias = est.coef_, est.intercept_
                if len(there) == 2:
                    coef, bias = np.vstack([-coef / 2, coef / 2]), np.hstack([-bias / 2, bias / 2])
                w[there], b[there] = coef, bias
        with torch.no_grad():
            top.weight.copy_(torch.from_numpy(w.astype("f4")))
            top.bias.copy_(torch.from_numpy(b.astype("f4")))

    def training(self, on):
        # al ajustar, las capas de normalización siguen con las medias con las que se entrenó
        self.net.train(on and self.scratch)

    def _out(self, features):
        return self.net.top((features - self.shift[0]) / self.shift[1])

    def _wrong(self, out, y):
        import torch
        if self.classes:
            return torch.nn.functional.cross_entropy(
                out, torch.from_numpy(y.astype("i8")).to(self.device),
                label_smoothing=.05 if self.scratch and self.net.training else 0.)
        real = torch.from_numpy(((y - self.centre) / self.scale).astype("f4")).to(self.device)
        return torch.nn.functional.mse_loss(out[:, 0], real)

    def loss(self, step):
        size, seed = min(self.recipe["batch"], self.n), self.recipe["seed"]
        turn, place = divmod(step, max(1, self.n // size))         # una vuelta a todas cada vez
        rows = seeded(seed, turn, 4).permutation(self.n)[place * size:(place + 1) * size]
        if len(rows) < 2:
            return None                                  # la normalización no puede con una
        g, pixels = seeded(seed, step), self.pictures.get(np.sort(rows))
        return self._wrong(self._out(self._features(None, True, moved(pixels, g))),
                           self.y[np.sort(rows)])

    def measure(self):
        """Lo mismo que se mide después: el logaritmo de la pérdida, o el RMSE."""
        import torch
        self.training(False)
        # desde cero, nunca más de golpe que al aprender: la memoria es la que se ha calculado
        total, most = 0., min(64, self.recipe["batch"]) if self.scratch else 64
        with torch.no_grad():
            for a in range(0, len(self.vy), most):
                b = min(a + most, len(self.vy))
                out = self._out(self._features(np.arange(self.n + a, self.n + b)))
                total += self._wrong(out, self.vy[a:b]).item() * (b - a)
        value = total / len(self.vy)
        return value if self.classes else float(np.sqrt(value) * self.scale)


def moved(pixels, g):
    """Las mismas imágenes algo desplazadas y con otra luz. Sin reflejarlas: en letras o en
    radiografías, el lado importa."""
    n, _, high, wide = pixels.shape
    out, far = np.empty_like(pixels), (high // 12, wide // 12)
    for i in range(n):
        up, left = (int(g.integers(-f, f + 1)) for f in far)
        rows = np.clip(np.arange(high) + up, 0, high - 1)
        columns = np.clip(np.arange(wide) + left, 0, wide - 1)
        out[i] = pixels[i][:, rows][:, :, columns]
    light = g.uniform(.85, 1.15, (n, 1, 1, 1)).astype("f4")
    return np.clip(out * light, 0, 255).astype("u1")
