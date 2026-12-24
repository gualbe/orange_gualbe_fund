# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""TabICL: clasificación y regresión de tablas (biblioteca ``tabicl``)."""
import json
import os

from .base import Loaded
from .table import TableAdapter


class TabICL(TableAdapter):
    can = ("predict", "fit")
    OPTIONS = {"n_estimators": int, "random_state": int, "softmax_temperature": float,
               "batch_size": int, "outlier_threshold": float}

    def load(self, folder, delta, options, part, device, ctx):
        from safetensors.torch import load_file
        from tabicl._model.tabicl import TabICL as Net
        self._no_delta(delta)
        with open(os.path.join(folder, part + ".json"), encoding="utf-8") as f:
            config = json.load(f)
        net = Net(**config)
        net.load_state_dict(load_file(os.path.join(folder, part + ".safetensors")))
        return Loaded(net.eval().to(device), device, config)

    @staticmethod
    def _estimator(kind, model, options):
        """El estimador de la biblioteca, con la red ya cargada en vez de leída del disco."""
        def ready():
            est.model_, est.model_config_, est.model_path_ = model.module, model.extra, None
        est = kind(device=model.device, allow_auto_download=False, **options)
        est._load_model = ready
        return est

    def classify(self, model, x, y, new, params, options):
        from tabicl import TabICLClassifier
        return self._estimator(TabICLClassifier, model, options).fit(x, y).predict_proba(new)

    def regress(self, model, x, y, new, levels, params, options):
        from tabicl import TabICLRegressor
        options = {k: v for k, v in options.items() if k != "softmax_temperature"}
        est = self._estimator(TabICLRegressor, model, options).fit(x, y)
        if not levels:
            return est.predict(new), None
        out = est.predict(new, output_type=["mean", "quantiles"], alphas=levels)
        return out["mean"], out["quantiles"]
