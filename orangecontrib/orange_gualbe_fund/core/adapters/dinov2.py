# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""DINOv2, de Meta: representación de imágenes (biblioteca ``transformers``)."""
import json
import os

from .base import Loaded
from .image import ImageAdapter


class DINOv2(ImageAdapter):
    can = ("embed", "fit")

    def load(self, folder, delta, options, part, device, ctx):
        from transformers import AutoConfig, AutoImageProcessor, AutoModel
        from . import tuning
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            tuning.bounded(json.load(f))
        config = AutoConfig.from_pretrained(folder, trust_remote_code=False, local_files_only=True)
        tuning.fitting(lambda: AutoModel.from_config(config, trust_remote_code=False),
                       os.path.join(folder, "model.safetensors"))
        net = AutoModel.from_pretrained(folder, trust_remote_code=False, local_files_only=True)
        processor = AutoImageProcessor.from_pretrained(folder, trust_remote_code=False,
                                                       local_files_only=True)
        if delta is not None:
            tuning.apply(net, delta)
        return Loaded(net.eval().to(device), device, processor)

    def pixels(self, model, images):
        return model.extra(images=images, return_tensors="pt")["pixel_values"].to(model.device)

    def features(self, model, pixels):
        return model.module(pixel_values=pixels).last_hidden_state[:, 0]

    def colours(self, model):
        return model.extra.image_mean, model.extra.image_std

    def parts(self, net):
        layers = [n for n, _ in net.named_modules()
                  if n.rsplit(".", 1)[-1] in ("q_proj", "v_proj", "query", "value")]
        last = max((n.split("layer.")[1].split(".")[0] for n in layers), key=int)
        return layers, [n for n, _ in net.named_parameters()
                        if "layer.%s." % last in n or n.startswith("layernorm.")]
