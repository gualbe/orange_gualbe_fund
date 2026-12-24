# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""SigLIP 2, de Google: clasifica imágenes por el nombre de las clases (``transformers``)."""
from .base import Loaded, ModelError
from .image import ImageAdapter

TEMPLATE = "This is a photo of {}."


class SigLIP(ImageAdapter):
    can = ("predict", "embed")

    def load(self, folder, delta, options, part, device, ctx):
        from transformers import AutoModel, AutoProcessor
        self._no_delta(delta)
        net = AutoModel.from_pretrained(folder, trust_remote_code=False, local_files_only=True)
        processor = AutoProcessor.from_pretrained(folder, trust_remote_code=False,
                                                  local_files_only=True)
        return Loaded(net.eval().to(device), device, processor)

    def _pixels(self, model, images):
        return model.extra.image_processor(images=images, return_tensors="pt").to(model.device)

    def embed(self, model, params, arrays, ctx):
        return self.run(model, params, arrays, ctx, lambda images: {
            "embedding": _tensor(model.module.get_image_features(**self._pixels(model, images)))})

    def predict(self, model, params, arrays, ctx):
        """``proba`` suma 1 entre las clases; ``score`` es lo que encaja cada una por separado."""
        import torch
        labels = [str(v).strip() for v in params.get("labels") or ()]
        template = params.get("template") or TEMPLATE
        if len(labels) < 2 or not all(labels) or "{}" not in template:
            raise ModelError("At least two class names are needed.")
        texts = model.extra.tokenizer([template.replace("{}", v) for v in labels],
                                      padding="max_length", max_length=64, truncation=True,
                                      return_tensors="pt").to(model.device)

        def work(images):
            out = model.module(**self._pixels(model, images), input_ids=texts["input_ids"])
            logits = out.logits_per_image.float()
            return {"proba": torch.softmax(logits, 1), "score": torch.sigmoid(logits)}
        data, out = self.run(model, params, arrays, ctx, work)
        return dict(data, labels=labels), out


def _tensor(out):
    """Según la versión, la biblioteca devuelve el tensor o un objeto que lo lleva."""
    return out if hasattr(out, "float") else out.pooler_output
