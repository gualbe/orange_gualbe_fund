# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""TabFM, de Google: clasificación y regresión de tablas (biblioteca ``tabfm``).

Los pesos no son de uso comercial. La biblioteca publicada (1.0.1) es la de TabFM 1.0; la 1.1 se
carga con ella de forma estricta, así que, si su red fuera otra, daría error y no números malos.
"""
import os

from .base import Loaded, ModelError
from .table import TableAdapter


class TabFM(TableAdapter):
    HARD = ("max_classes",)
    OPTIONS = {"n_estimators": int, "random_state": int, "batch_size": int,
               "outlier_threshold": float}

    def part(self, params):
        return params["task"] + "/"

    def load(self, folder, delta, options, part, device, ctx):
        import torch
        from tabfm.src.pytorch.tabfm_v1_0_0 import TabFM_HF
        self._no_delta(delta)
        try:
            net = TabFM_HF.from_pretrained(os.path.join(folder, part.strip("/")),
                                           local_files_only=True)
        except (RuntimeError, TypeError) as e:
            raise ModelError("The library of the engine cannot open this version of the "
                             "model.") from e
        # en coma flotante de 16 bits, como lo carga la propia biblioteca
        return Loaded(net.to(torch.bfloat16).to(device).eval(), device)

    @staticmethod
    def _frame(x, params):
        """TabFM distingue las columnas categóricas por su tipo."""
        import numpy as np
        import pandas as pd
        out = pd.DataFrame(x, columns=["c%d" % i for i in range(x.shape[1])])
        for i in params.get("categorical") or ():
            name = "c%d" % i
            out[name] = pd.Series([None if np.isnan(v) else "v%g" % v for v in x[:, i]],
                                  dtype=object)
        return out

    def classify(self, model, x, y, new, params, options):
        from tabfm import TabFMClassifier
        est = TabFMClassifier(model=model.module, **options)
        return est.fit(self._frame(x, params), y).predict_proba(self._frame(new, params))

    def regress(self, model, x, y, new, levels, params, options):
        from tabfm import TabFMRegressor
        est = TabFMRegressor(model=model.module, **options)
        return est.fit(self._frame(x, params), y).predict(self._frame(new, params)), None
