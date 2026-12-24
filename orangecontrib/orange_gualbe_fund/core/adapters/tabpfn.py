# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""TabPFN, de Prior Labs, con sus pesos cargados desde el almacén.

Sus autores piden iniciar sesión y aceptar la licencia en su web, una vez. Eso lo hace su propia
biblioteca (``tabpfn.browser_auth``): abre el navegador, espera a que el usuario termine, comprueba
la sesión con su servidor y guarda la credencial donde ella decide (``~/.cache/tabpfn``). El add-on
no la lee, no la guarda y no baja los pesos por otro camino: ``sources.download`` se niega con
``LoginRequired``, y ``obtain`` los pide con ``download_model``, que vuelve a comprobarlo todo.

La biblioteca solo abre el navegador si hay un terminal, como señal de que hay alguien delante. Aquí
quien está delante acaba de pulsar el botón, así que se le da una entrada que dice que sí y por la
que no llega nada: la sesión se inicia en el navegador, nunca escribiendo una clave.
"""
import os
import sys
import threading

from .base import Loaded, ModelError
from .table import TableAdapter

WAITING, DOWNLOADING = ("Waiting for you to sign in, in the browser…", "Downloading the model…")


class _Present:
    """Entrada estándar de alguien que está delante y no escribe. Al cerrarla, la biblioteca
    entiende que se ha rendido y deja de esperar."""

    def __init__(self):
        import socket
        self._mine, self._other = socket.socketpair()      # select() admite sockets también en Windows

    def isatty(self):
        return True

    def fileno(self):
        return self._mine.fileno()

    def readline(self):
        return ""

    def give_up(self):
        self._other.close()

    def close(self):
        self._other.close()
        self._mine.close()


class TabPFN(TableAdapter):
    extra = "tabpfn"              # añadido del motor que necesita (``Engine.install``)
    HARD = ("max_classes",)
    OPTIONS = {"n_estimators": int, "random_state": int, "softmax_temperature": float,
               "balance_probabilities": bool}

    def needs(self, part, name, names):
        # desde la 3.5, un solo fichero sirve para las dos tareas
        return name.startswith(part) or not any(n.startswith(part) for n in names)

    def wants_gpu(self, gpu, options, params, arrays):
        return True                                       # sin medir: no hay pesos para hacerlo

    # -- conseguirlo ---------------------------------------------------------------------

    def obtain(self, params, ctx):
        from tabpfn.browser_auth import ensure_license_accepted
        from tabpfn.constants import ModelVersion
        from tabpfn.model_loading import download_model
        from pathlib import Path
        sizes, folder = params["files"], params["folder"]
        total, over, stopped = sum(sizes.values()), threading.Event(), threading.Event()
        here, before, stage = _Present(), sys.stdin, [WAITING]

        def watch():
            while not over.wait(.3):
                done = _weight(folder) if stage[0] == DOWNLOADING else 0
                try:
                    ctx.progress(stage[0], min(done, total), total)
                except Exception:  # pylint: disable=broad-except
                    stopped.set()                         # han pulsado parar
                    here.give_up()
                    return
        threading.Thread(target=watch, daemon=True).start()
        sys.stdin = here
        try:
            ensure_license_accepted(params["repo"].split("/")[1])
            stage[0] = DOWNLOADING
            for name in sizes:
                ctx.check()
                got = download_model(
                    Path(folder, name), version=ModelVersion(params["options"]["version"]),
                    which="regressor" if "regressor" in name else "classifier", model_name=name)
                if got != "ok":
                    raise got[0]
        except Exception as e:  # pylint: disable=broad-except
            if stopped.is_set():
                ctx.check()
            raise ModelError("{} could not be obtained: {}", "TabPFN",
                             " ".join(str(e).split())[:600] or type(e).__name__) from e
        finally:
            over.set()
            sys.stdin = before
            here.close()
        return {}

    def convert(self, path, folder, name):
        """Un ``.ckpt`` abierto en modo solo pesos, en el formato seguro de su biblioteca."""
        import pickle

        import torch
        from tabpfn.checkpoint import save_as_safetensors
        out = os.path.join(folder, name + ".safetensors")
        try:
            save_as_safetensors(torch.load(path, map_location="cpu", weights_only=True), out)
        except (pickle.UnpicklingError, TypeError, ValueError, AttributeError, RuntimeError,
                EOFError) as e:
            raise ModelError("The weights file cannot be opened safely.") from e
        return {name + ".safetensors": out}

    # -- usarlo --------------------------------------------------------------------------

    def load(self, folder, delta, options, part, device, ctx):
        from pathlib import Path

        from tabpfn.base import ModelSpecs
        from tabpfn.model_loading import load_model
        self._no_delta(delta)
        path = next(Path(folder).glob("*.safetensors"))
        net, criterion, shape, inference = load_model(path=path, estimator_type=part)
        return Loaded(net, device, ModelSpecs(
            net, shape, inference, criterion if part == "regressor" else None))

    @staticmethod
    def _settings(model, params, options):
        return dict(options, model_path=model.extra, device=model.device,
                    categorical_features_indices=list(params.get("categorical") or ()) or None,
                    ignore_pretraining_limits=True)       # los límites los avisa el add-on

    def classify(self, model, x, y, new, params, options):
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(**self._settings(model, params, options)).fit(x, y) \
            .predict_proba(new)

    def regress(self, model, x, y, new, levels, params, options):
        import numpy as np
        from tabpfn import TabPFNRegressor
        est = TabPFNRegressor(**self._settings(model, params, {
            k: v for k, v in options.items() if k != "balance_probabilities"})).fit(x, y)
        if not levels:
            return est.predict(new), None
        out = est.predict(new, output_type="main", quantiles=levels)
        return out["mean"], np.stack(out["quantiles"], axis=1)


def _weight(folder):
    """Lo que ocupa una carpeta mientras se baja algo en ella."""
    done = 0
    for d, _, names in os.walk(folder):
        for n in names:
            try:
                done += os.path.getsize(os.path.join(d, n))
            except OSError:                               # la acaba de cambiar de nombre
                pass
    return done
