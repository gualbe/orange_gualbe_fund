# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""DINOv2, de Meta: representación de imágenes (biblioteca ``transformers``)."""
from .base import Loaded
from .image import ImageAdapter


class DINOv2(ImageAdapter):
    can = ("embed", "fit")

    def load(self, folder, delta, options, part, device, ctx):
        from transformers import AutoImageProcessor, AutoModel
        self._no_delta(delta)
        net = AutoModel.from_pretrained(folder, trust_remote_code=False, local_files_only=True)
        processor = AutoImageProcessor.from_pretrained(folder, trust_remote_code=False,
                                                       local_files_only=True)
        return Loaded(net.eval().to(device), device, processor)

    def embed(self, model, params, arrays, ctx):
        def work(images):
            x = model.extra(images=images, return_tensors="pt").to(model.device)
            return {"embedding": model.module(**x).last_hidden_state[:, 0]}
        return self.run(model, params, arrays, ctx, work)
