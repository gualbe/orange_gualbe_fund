# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Modelos diminutos y sin entrenar de las familias de uso restringido, para probar sus
adaptadores sin descargar los de verdad. Lo lanza ``verificar_motor.py``.

    python -I -S _diminutos.py <carpeta> <site>...
"""
import json
import os
import sys

sys.path.extend(sys.argv[2:])
RAIZ = sys.argv[1]

import timm                                                                  # noqa: E402
import torch                                                                 # noqa: E402
from tabfm.src.pytorch.tabfm_v1_0_0 import TabFM_HF                           # noqa: E402
from timesfm3.torch import configs, model                                    # noqa: E402

torch.manual_seed(1)
red = model.TimesFM3Torch(
    input_patch_len=8, output_patch_len=16,
    residual_block_config=configs.ResidualBlockConfig(
        hidden_dims=32, output_dims=32, use_bias=False, activation="relu"),
    transformer_config=configs.StackedTransformersConfig(
        num_layers=2, transformer=configs.TransformerConfig(
            model_dims=32, hidden_dims=32, num_heads=4, attention_norm="rms",
            feedforward_norm="rms", qk_norm="rms", use_rope_seq=True, use_rope_var=False,
            use_bias=False, ff_activation="relu", deterministic=True)))
red.save_pretrained(os.path.join(RAIZ, "timesfm3"))

for tarea in ("classification", "regression"):
    ruta = os.path.join(RAIZ, "tabfm", tarea)
    red = TabFM_HF(embed_dim=16, max_classes=10, is_classifier=tarea == "classification")
    red.save_pretrained(ruta)
    # el config.json de los de verdad dice la tarea así
    with open(os.path.join(ruta, "config.json"), encoding="utf-8") as f:
        conf = json.load(f)
    conf.pop("is_classifier", None)
    with open(os.path.join(ruta, "config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(conf, task=tarea), f)

for nombre, arq in (("dinov3", "vit_small_patch16_dinov3"), ("convnextv2", "convnextv2_atto")):
    red = timm.create_model(arq, pretrained=False)
    timm.models.save_for_hf(red, os.path.join(RAIZ, nombre), safe_serialization=True)
print("ok")
