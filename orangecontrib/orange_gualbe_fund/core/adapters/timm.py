# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Modelos de timm: MobileNet, EfficientNet, ResNet, ViT, DINOv3, ConvNeXt V2…"""
import json
import os

from .base import Loaded, ModelError
from .image import ImageAdapter


class Timm(ImageAdapter):
    can = ("predict", "embed", "fit")

    def load(self, folder, delta, options, part, device, ctx):
        import timm
        from . import tuning
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            config = tuning.bounded(json.load(f))
        tuning.fitting(lambda: self._net(config), os.path.join(folder, "model.safetensors"))
        net = timm.create_model("local-dir:" + folder, pretrained=True)
        if delta is not None:
            tuning.apply(net, delta)
        return self._ready(net.eval(), device)

    @staticmethod
    def _net(config):
        """La red sin sus pesos. Como hace timm, los argumentos del modelo mandan sobre lo demás; lo
        que no es de la red (de dónde leer pesos, por ejemplo) no se le pasa."""
        import inspect
        import timm
        args = {"num_classes": config.get("num_classes", 0), **(config.get("model_args") or {})}
        for name in inspect.signature(timm.create_model).parameters:
            args.pop(name, None)
        return timm.create_model(config["architecture"], pretrained=False,
                                 pretrained_cfg_overlay=config.get("pretrained_cfg"), **args)

    @staticmethod
    def _ready(net, device):
        from timm.data import create_transform, resolve_data_config
        return Loaded(net.to(device), device, create_transform(**resolve_data_config({}, model=net)))

    def create(self, config, part, device):
        return self._ready(self._net(config), device)

    def pixels(self, model, images):
        import torch
        return torch.stack([model.extra(i) for i in images]).to(model.device)

    def features(self, model, pixels):
        net = model.module
        return net.forward_head(net.forward_features(pixels), pre_logits=True)

    def colours(self, model):
        last = model.extra.transforms[-1]
        return last.mean, last.std

    def parts(self, net):
        import torch
        from timm.models import group_parameters
        head = net.get_classifier()
        layers = [(n, m) for n, m in net.named_modules() if m is not head and (
            isinstance(m, torch.nn.Linear) or isinstance(m, torch.nn.Conv2d) and m.groups == 1)]
        attention = [n for n, _ in layers if n.rsplit(".", 1)[-1] in ("qkv", "q_proj", "v_proj")]
        mine = {id(p) for p in head.parameters()} if head is not None else set()
        own = {n for n, p in net.named_parameters() if id(p) not in mine}
        groups = [[n for n in names if n in own] for _, names in sorted(group_parameters(
            net, net.group_matcher(coarse=False)).items())]
        return attention or [n for n, _ in layers[1:]], sum([g for g in groups if g][-2:], [])

    def predict(self, model, params, arrays, ctx):
        """Probabilidades de las clases con las que se entrenó el modelo."""
        import torch
        if not model.module.num_classes:
            raise ModelError("This model cannot do that.")
        data, out = self.run(model, params, arrays, ctx, lambda images: {
            "proba": torch.softmax(model.module(self.pixels(model, images)).float(), 1)})
        return dict(data, labels=self._labels(model.module)), out

    @staticmethod
    def _labels(net):
        from timm.data import ImageNetInfo, infer_imagenet_subset
        subset = infer_imagenet_subset(net)
        if not subset:
            return [str(i) for i in range(net.num_classes)]
        info = ImageNetInfo(subset)
        return [info.index_to_description(i) for i in range(net.num_classes)]
