# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Adaptadores: cómo se usa cada familia de modelos. Añadir una es añadir un fichero.

Se pueden importar en Orange para mirar límites y opciones: ninguno importa PyTorch hasta que
el proceso motor carga un modelo.
"""
import importlib

from .base import Adapter, Loaded, ModelError, Sizes, check_limits  # noqa: F401

_ADAPTERS = {"tabicl": "TabICL", "tabfm": "TabFM", "tabpfn": "TabPFN", "chronos": "Chronos",
             "timesfm3": "TimesFM3", "dinov2": "DINOv2", "siglip": "SigLIP", "timm": "Timm"}
# Lo que se carga para saber si el motor funciona, y las versiones que se apuntan
LIBRARIES = ("torch", "torchvision", "transformers", "safetensors", "tabicl", "chronos", "timm",
             "peft", "timesfm3.torch", "tabfm", "xgboost")
PACKAGES = ("torch", "torchvision", "transformers", "safetensors", "tabicl",
            "chronos-forecasting", "timm", "peft", "timesfm", "tabfm", "xgboost", "numpy",
            "scikit-learn")
_ready = {}


def names():
    return tuple(_ADAPTERS)


def get(name):
    """El adaptador de una familia."""
    if name not in _ADAPTERS:
        raise ModelError("This model needs a newer version of the add-on.")
    if name not in _ready:
        module = importlib.import_module("." + name, __name__)
        _ready[name] = getattr(module, _ADAPTERS[name])()
    return _ready[name]


def convert(kind, path, folder, name):
    """Convierte un ``.ckpt`` en ``name.safetensors`` y ``name.json``, dentro del motor.

    Se abre en modo solo pesos: un fichero con código no se ejecuta, da error.
    """
    import json
    import os
    import pickle

    import torch
    from safetensors.torch import save_file
    if kind == "tabpfn":
        return get(kind).convert(path, folder, name)
    if kind != "tabicl":
        raise ModelError("This model needs a newer version of the add-on.")
    try:
        content = torch.load(path, map_location="cpu", weights_only=True)
        config, state = content["config"], content["state_dict"]
        text = json.dumps(config, sort_keys=True, indent=1)
        tensors = {str(k): v.detach().clone().contiguous() for k, v in state.items()}
    except (pickle.UnpicklingError, KeyError, TypeError, AttributeError, RuntimeError,
            EOFError) as e:
        raise ModelError("The weights file cannot be opened safely.") from e
    out = {name + ".safetensors": os.path.join(folder, name + ".safetensors"),
           name + ".json": os.path.join(folder, name + ".json")}
    save_file(tensors, out[name + ".safetensors"], metadata={"format": "pt"})
    with open(out[name + ".json"], "w", encoding="utf-8") as f:
        f.write(text)
    return out
