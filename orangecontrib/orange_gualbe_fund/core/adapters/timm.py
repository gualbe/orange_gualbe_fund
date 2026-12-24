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
        from timm.data import create_transform, resolve_data_config
        self._no_delta(delta)
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
        cfg = dict(config.get("pretrained_cfg") or {})
        kwargs = dict(config.get("model_args") or {})
        for key in ("num_classes", "global_pool"):
            if key in config:
                kwargs.setdefault(key, config[key])
        net = timm.create_model(config["architecture"], pretrained=False, pretrained_cfg=cfg,
                                checkpoint_path=os.path.join(folder, "model.safetensors"),
                                **kwargs)
        transform = create_transform(**resolve_data_config({}, model=net))
        return Loaded(net.eval().to(device), device, transform)

    def _pixels(self, model, images):
        import torch
        return torch.stack([model.extra(i) for i in images]).to(model.device)

    def embed(self, model, params, arrays, ctx):
        net = model.module
        return self.run(model, params, arrays, ctx, lambda images: {
            "embedding": net.forward_head(net.forward_features(self._pixels(model, images)),
                                          pre_logits=True)})

    def predict(self, model, params, arrays, ctx):
        """Probabilidades de las clases con las que se entrenó el modelo."""
        import torch
        if not model.module.num_classes:
            raise ModelError("This model cannot do that.")
        data, out = self.run(model, params, arrays, ctx, lambda images: {
            "proba": torch.softmax(model.module(self._pixels(model, images)).float(), 1)})
        return dict(data, labels=self._labels(model.module)), out

    @staticmethod
    def _labels(net):
        from timm.data import ImageNetInfo, infer_imagenet_subset
        subset = infer_imagenet_subset(net)
        if not subset:
            return [str(i) for i in range(net.num_classes)]
        info = ImageNetInfo(subset)
        return [info.index_to_description(i) for i in range(net.num_classes)]
