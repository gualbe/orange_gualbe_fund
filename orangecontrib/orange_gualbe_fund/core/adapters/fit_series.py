# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Entrenar modelos de series: ajustar Chronos-2, o uno propio con su misma arquitectura.

El modelo ve un trozo de una serie y tiene que pronosticar lo que sigue. La normalización de cada
trozo sale solo de lo que ve, dentro del propio modelo.
"""
import numpy as np

from .base import ModelError
from .tuning import Problem, seeded

ORIGINS = 3                   # desde cuántos momentos se mide cada serie


def windows(series, horizon, origins, least):
    """``[(serie, hasta dónde se ve)]`` para medir: los últimos ``horizon`` pasos, y los de antes."""
    out = []
    for i, (y, start) in enumerate(series):
        for j in range(origins):
            end = len(y) - (j + 1) * horizon
            if end < max(least, start):
                break
            if np.isfinite(y[end:end + horizon]).any() and np.isfinite(y[:end]).sum() >= least:
                out.append((i, end))
    return out


class SeriesProblem(Problem):
    """``trained``: las series de las que se aprende. ``checked``: ``(serie, desde dónde se puede
    pronosticar)`` para medir. ``invented``: parte de cada lote que son series inventadas."""

    def __init__(self, model, names, recipe, trained, checked, invented=0.):
        super().__init__(model.module, names, recipe, model.device)
        self.invented, self.starts_trained = invented, not invented
        h, self.context = recipe["horizon"], recipe["context"]
        self.size = model.module.chronos_config.output_patch_size
        self.patches = -(-h // self.size)
        self.least = min(max(h, 8), 64)
        self.trained = [y for y in trained if len(y) >= self.least + h
                        and np.isfinite(y).sum() > self.least]
        if not self.trained and invented < 1:
            raise ModelError("The series are too short to train with a horizon of {} steps: use a "
                             "shorter one.", h)
        # a las largas les tocan más trozos, sin que una sola se lleve todos
        long = np.sqrt([len(y) for y in self.trained]) if self.trained else np.zeros(0)
        self.share = long / long.sum() if len(long) else long
        self.checks = windows(checked, h, ORIGINS, self.least)
        self.checked = [y for y, _ in checked]
        if invented and not self.checks:             # sin datos: con series inventadas aparte
            g = seeded(recipe["seed"] + 2 ** 31, 0, 3)
            self.checked = list(invent(g, 128, self.context + h))
            self.checks = [(i, self.context) for i in range(128)]
        if not self.checks:
            raise ModelError("The validation series are too short to measure a horizon of {} "
                             "steps.", h)

    def _batch(self, cuts):
        """``(contexto, futuro)`` de unos trozos ``(serie, hasta dónde)``, con NaN a la izquierda."""
        h = self.recipe["horizon"]
        wide = max(min(end, self.context) for _, end in cuts)
        # pocos anchos distintos: si no, la GPU guarda memoria para cada uno
        wide = min(self.context, -(-wide // 64) * 64)
        past = np.full((len(cuts), wide), np.nan, dtype="f4")
        ahead = np.full((len(cuts), h), np.nan, dtype="f4")
        for k, (y, end) in enumerate(cuts):
            some = y[max(0, end - wide):end]
            past[k, wide - len(some):] = some
            real = y[end:end + h]
            ahead[k, :len(real)] = real
        return past, ahead

    def _forward(self, past, ahead):
        import torch
        put = lambda v: torch.from_numpy(v).to(self.device)
        return self.net(context=put(past), future_target=put(ahead),
                        num_output_patches=self.patches)

    def loss(self, step):
        g, h = seeded(self.recipe["seed"], step), self.recipe["horizon"]
        many, cuts = self.recipe["batch"], []
        made = int(round(many * (self.invented if self.trained else 1. if self.invented else 0.)))
        if made:
            cuts += [(y, self.context) for y in invent(g, made, self.context + h)]
        for i in g.choice(len(self.trained), many - made, p=self.share) if many > made else ():
            y = self.trained[i]
            end = int(g.integers(self.least, len(y) - h + 1))
            if np.isfinite(y[:end][-self.context:]).sum() >= 3 and np.isfinite(y[end:end + h]).any():
                cuts.append((y, end))
        if not cuts:
            return None
        return self._forward(*self._batch(cuts)).loss

    def measure(self):
        """MASE: el error medio entre lo que la serie suele cambiar de un paso al siguiente."""
        import torch
        self.training(False)
        h, out = self.recipe["horizon"], {}
        middle = int(np.argmin(np.abs(np.array(self.net.chronos_config.quantiles) - .5)))
        with torch.no_grad():
            for a in range(0, len(self.checks), 64):
                some = self.checks[a:a + 64]
                past, ahead = self._batch([(self.checked[i], end) for i, end in some])
                got = self._forward(past, ahead).quantile_preds[:, middle, :h].cpu().numpy()
                for (i, end), real, guess in zip(some, ahead, got):
                    known = self.checked[i][:end]
                    step = np.nanmean(np.abs(np.diff(known[np.isfinite(known)])))
                    if step > 0:
                        out.setdefault(i, []).append(np.nanmean(np.abs(real - guess)) / step)
        if not out:
            raise ModelError("The validation series do not change: there is nothing to forecast.")
        return float(np.mean([np.mean(v) for v in out.values()]))


def invent(g, many, length):
    """Series inventadas: tendencia, ciclos, un patrón que se repite, paseos, saltos y ruido."""
    t = np.arange(length)[None]
    one = lambda: g.random((many, 1))
    some = lambda p: one() < p
    y = (one() - .5) * 4 * t / length * some(.6)
    for _ in range(3):
        y = y + one() ** 2 * 2 * some(.6) * np.sin(2 * np.pi * (t / (4 + 60 * one()) + one()))
    periods = g.integers(4, 40, (many, 1))
    pattern = g.normal(size=(many, 40)) * one() * 1.5 * some(.5)
    y = y + np.take_along_axis(pattern, t % periods, axis=1)
    y = y + np.cumsum(g.normal(size=(many, length)), axis=1) * .15 * one() * some(.5)
    y = y + (t > g.integers(0, 2 * length, (many, 1))) * g.normal(size=(many, 1)) * 2 * some(.4)
    y = y + g.normal(size=(many, length)) * one() * .4
    return (y * 10 ** (one() * 3 - 1) + (one() - .5) * 100).astype("f4")
