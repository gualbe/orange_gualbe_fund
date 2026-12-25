# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Lo común a todos los entrenamientos con PyTorch: qué parte de un modelo aprende, el paso de
optimización, y el ajuste, que es lo único que se guarda cuando se parte de otro modelo.

Un ajuste son dos ficheros: ``delta.json`` dice qué capas llevan LoRA, y ``delta.safetensors``
tiene sus matrices (``lora/…``) y los pesos cambiados enteros (``full/…``). Al cargarlo se suma a
los pesos del modelo base. Puede venir de cualquiera: se comprueba todo y no ejecuta nada.
"""
import json
import os
import re

import numpy as np

from .base import ModelError

FORMAT = 1
MAX_RANK = 256
_DEEP = re.compile(r"(layers|blocks|depth|depths)\Z")


def bounded(config):
    """Falla si una configuración pide algo absurdo: podría agotar la memoria al construirla."""
    def look(value, key=""):
        if isinstance(value, dict):
            return len(value) <= 500 and all(look(v, str(k)) for k, v in value.items())
        if isinstance(value, (list, tuple)):
            return len(value) <= 2000 and all(look(v, key) for v in value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return abs(value) <= (256 if _DEEP.search(key) else 200_000)
        return True
    if not look(config):
        raise ModelError("The description of the model asks for sizes that make no sense.")
    return config


def fitting(make, path):
    """Falla si la red que describe una configuración no tiene el tamaño de sus pesos. Se mira sin
    reservar memoria para ella."""
    import torch
    from ..safetensors import read
    with torch.device("meta"):
        wanted = sum(v.numel() for v in make().state_dict().values())
    if wanted > 2 * read(path).parameters + 10 ** 6:
        raise ModelError("The description of the model asks for sizes that make no sense.")


# -- ajustes -------------------------------------------------------------------------------------

def _config(lora):
    from peft import LoraConfig
    return LoraConfig(r=lora["rank"], lora_alpha=lora["alpha"], target_modules=lora["targets"])


def inject(net, lora):
    """Pone LoRA en unas capas de la red, sin cambiar lo que calcula todavía. Devuelve el envoltorio
    de ``peft``; ``net`` también queda cambiada."""
    import torch
    from peft import get_peft_model
    kinds = dict(net.named_modules())
    if not lora["targets"] or any(not isinstance(kinds.get(t), (torch.nn.Linear, torch.nn.Conv2d))
                                  for t in lora["targets"]):
        raise ModelError("The adjustment does not match its base model.")
    return get_peft_model(net, _config(lora))


def _read(folder):
    from ..safetensors import load
    with open(os.path.join(folder, "delta.json"), encoding="utf-8") as f:
        spec = json.load(f)
    try:
        lora = spec["lora"]
        if spec["format"] > FORMAT:
            raise ModelError("This model needs a newer version of the add-on.")
        ok = lora is None or (
            type(lora["rank"]) is int and 1 <= lora["rank"] <= MAX_RANK
            and isinstance(lora["alpha"], (int, float)) and 0 < lora["alpha"] <= 10 * MAX_RANK
            and isinstance(lora["targets"], list) and 0 < len(lora["targets"]) <= 5000
            and all(isinstance(t, str) for t in lora["targets"]))
    except (KeyError, TypeError) as e:
        raise ModelError("The description of the model is damaged.") from e
    if not ok:
        raise ModelError("The description of the model is damaged.")
    return spec, load(os.path.join(folder, "delta.safetensors"))[0]


def _fill(net, wrapped, arrays):
    """Pone los números de un ajuste en una red que ya tiene sus capas de LoRA."""
    import torch
    lora = {k[5:]: torch.from_numpy(v) for k, v in arrays.items() if k.startswith("lora/")}
    full = {k[5:]: torch.from_numpy(v) for k, v in arrays.items() if k.startswith("full/")}
    if len(lora) + len(full) != len(arrays):
        raise ModelError("The adjustment does not match its base model.")
    if wrapped is not None:
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        there = get_peft_model_state_dict(wrapped)
        if {k: v.shape for k, v in there.items()} != {k: v.shape for k, v in lora.items()}:
            raise ModelError("The adjustment does not match its base model.")
        set_peft_model_state_dict(wrapped, lora)
    elif lora:
        raise ModelError("The adjustment does not match its base model.")
    mine = {**dict(net.named_parameters()), **dict(net.named_buffers())}
    if any(k not in mine or mine[k].shape != v.shape for k, v in full.items()):
        raise ModelError("The adjustment does not match its base model.")
    with torch.no_grad():
        for k, v in full.items():
            mine[k].copy_(v)


def apply(net, folder):
    """La red con un ajuste ya sumado a sus pesos: queda como una normal, igual de rápida."""
    spec, arrays = _read(folder)
    wrapped = inject(net, spec["lora"]) if spec["lora"] else None
    _fill(net, wrapped, arrays)
    if wrapped is None:
        return net
    out = wrapped.merge_and_unload(safe_merge=True)
    for p in out.parameters():
        p.requires_grad_(False)
    return out


def attach(net, recipe, targets, last, delta=None):
    """Prepara una red para ajustarla. Devuelve ``(ajuste, nombres de lo que aprende)``.

    ``targets``: las capas que pueden llevar LoRA. ``last``: los pesos de sus últimas capas.
    ``delta``: carpeta con el ajuste del que se sigue, que tiene que ser del mismo tipo.
    """
    old = _read(delta) if delta else None
    if recipe["mode"] == "lora":
        lora = {"rank": recipe["rank"], "alpha": 2 * recipe["rank"], "targets": sorted(targets)}
        if old is not None and old[0]["lora"] != lora:
            raise ModelError("To go on training a version, use the same way of adjusting it: the "
                             "same layers and the same size.")
        wrapped, learn = inject(net, lora), None
    else:
        if old is not None and old[0]["lora"] is not None:
            raise ModelError("To go on training a version, use the same way of adjusting it: the "
                             "same layers and the same size.")
        lora, wrapped, learn = None, None, set(last)
    if old is not None:
        _fill(net, wrapped, old[1])
    names = [n for n, _ in net.named_parameters() if ("lora_" in n if learn is None else n in learn)]
    return Delta(net, wrapped, lora, names), names


class Delta:
    """El ajuste de una red que se está entrenando."""

    def __init__(self, net, wrapped, lora, names):
        self.net, self.wrapped, self.lora, self.names = net, wrapped, lora, names

    def save(self, folder):
        from ..safetensors import write
        if self.wrapped is not None:
            from peft import get_peft_model_state_dict
            arrays = {"lora/" + k: _array(v)
                      for k, v in get_peft_model_state_dict(self.wrapped).items()}
        else:
            mine = dict(self.net.named_parameters())
            arrays = {"full/" + n: _array(mine[n]) for n in self.names}
        with open(os.path.join(folder, "delta.safetensors"), "wb") as f:
            write(f, arrays, {"format": "pt"})
        with open(os.path.join(folder, "delta.json"), "w", encoding="utf-8") as f:
            json.dump({"format": FORMAT, "lora": self.lora}, f, indent=1)


def save_whole(net, folder, name, config, config_name):
    """Los ficheros de un modelo entero, el que se ha entrenado desde cero."""
    from ..safetensors import write
    with open(os.path.join(folder, name), "wb") as f:
        write(f, {k: _array(v) for k, v in net.state_dict().items()}, {"format": "pt"})
    with open(os.path.join(folder, config_name), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=1, sort_keys=True)


def _array(tensor):
    return np.array(tensor.detach().cpu().numpy())        # una copia, no una vista


# -- entrenar ------------------------------------------------------------------------------------

def seeded(seed, step, part=0):
    """Generador de numpy de un paso: depende solo de la semilla y del número de paso."""
    return np.random.default_rng([seed, step, part])


def _repeatable(table):
    """Una tabla de vectores que, al aprender, da siempre lo mismo.

    En la GPU de Apple, el gradiente de ``Embedding`` suma en paralelo sobre la misma posición y
    cambia en el último decimal de una vez a otra. En miles de pasos eso acaba en otro modelo.
    Como producto de matrices, el resultado es el mismo y no cambia.
    """
    from torch.nn.functional import one_hot
    if table.padding_idx is None and table.max_norm is None and not table.sparse \
            and table.num_embeddings <= 4096:
        table.forward = lambda ids: one_hot(ids.long(), table.num_embeddings).to(
            table.weight.dtype) @ table.weight


class Problem:
    """Un entrenamiento con PyTorch, para ``training.run``. Quien hereda pone ``loss`` y
    ``measure``."""
    starts_trained = True         # parte de un modelo que ya sabe
    peak = 0                      # bytes de la GPU en el paso que más ha usado
    _need, _last, _fresh = 0, 0, True        # lo de un paso solo, lo del anterior, recién vaciada

    def __init__(self, net, names, recipe, device, buffers=False):
        import torch
        self.net, self.recipe, self.device = net, recipe, device
        learn = set(names)
        for n, p in net.named_parameters():
            p.requires_grad_(n in learn)
        self.params = {n: p for n, p in net.named_parameters() if p.requires_grad}
        if not self.params:
            raise ModelError("This model cannot do that.")
        # los contadores y medias de las capas de normalización también cambian al entrenar
        self.buffers = dict(net.named_buffers()) if buffers else {}
        saved = net.state_dict()
        self.buffers = {n: b for n, b in self.buffers.items() if n in saved}
        for module in net.modules():
            if type(module) is torch.nn.Embedding and module.weight.requires_grad:
                _repeatable(module)
        flat = [p for p in self.params.values() if p.ndim < 2]
        self.optimizer = torch.optim.AdamW(
            [{"params": [p for p in self.params.values() if p.ndim >= 2],
              "weight_decay": recipe.get("decay", .01)}, {"params": flat, "weight_decay": 0.}],
            lr=recipe["rate"], foreach=False, fused=False)

    def loss(self, step):
        """La pérdida del paso, o ``None`` si en este no hay nada que aprender."""
        raise NotImplementedError

    def training(self, on):
        self.net.train(on)

    def step(self, step, part):
        import torch
        torch.manual_seed((self.recipe["seed"] * 1_000_003 + step) % 2 ** 63)
        self.training(True)
        for g in self.optimizer.param_groups:
            g["lr"] = self.recipe["rate"] * part
        loss = self.loss(step)
        if loss is None:
            return None
        value = loss.item()
        if not np.isfinite(value):
            return value                          # sin dar el paso: estropearía los pesos
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.params.values()), 1.)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._spare()
        return value

    def _spare(self):
        """En la GPU de Apple, PyTorch guarda una reserva por cada tamaño de lote que ha visto. Se
        vacía si ha crecido en este paso y ya es más de lo que necesita uno solo, que se sabe por
        el primero después de vaciarla. Con lotes iguales no crece: vaciarla entonces no ahorra
        nada, y volver a pedirla en cada paso cuesta más que las cuentas."""
        import torch
        if self.device == "mps":
            held = torch.mps.driver_allocated_memory()
            self.peak = max(self.peak, held)
            if self._fresh:
                self._need = max(self._need, held)
            self._fresh = held > 2 ** 31 and held > self._last and held > 1.1 * self._need
            self._last = held
            if self._fresh:
                torch.mps.empty_cache()

    # -- estado: todo como matrices, sin pickle ------------------------------------------

    def weights(self):
        out = {"w/" + n: _array(p) for n, p in self.params.items()}
        out.update(("b/" + n, _array(b)) for n, b in self.buffers.items())
        return out

    def use(self, arrays):
        import torch
        with torch.no_grad():
            for n, p in self.params.items():
                p.copy_(torch.from_numpy(arrays["w/" + n]))
            for n, b in self.buffers.items():
                b.copy_(torch.from_numpy(np.asarray(arrays["b/" + n])))

    def state(self):
        out = self.weights()
        for n, p in self.params.items():
            for k, v in self.optimizer.state.get(p, {}).items():
                out["o/%s/%s" % (k, n)] = _array(v)
        return out

    def restore(self, arrays):
        import torch
        self.use(arrays)
        spec, place = self.optimizer.state_dict(), {id(p): n for n, p in self.params.items()}
        order = [place[id(p)] for g in self.optimizer.param_groups for p in g["params"]]
        kept = {i: {k: torch.from_numpy(np.asarray(arrays["o/%s/%s" % (k, n)]))
                    for k in ("step", "exp_avg", "exp_avg_sq") if "o/%s/%s" % (k, n) in arrays}
                for i, n in enumerate(order)}
        spec["state"] = {i: s for i, s in kept.items() if s}
        self.optimizer.load_state_dict(spec)
