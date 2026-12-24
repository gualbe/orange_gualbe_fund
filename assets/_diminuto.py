# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Un TabPFN diminuto y sin entrenar, hecho con su biblioteca, para probar la vía sin sus pesos.

    python -I -S _diminuto.py <carpetas de paquetes, separadas por «:»> <fichero de salida>

Lo lanza ``verificar_motor.py sesion``. No sirve para predecir: solo tiene la forma del de verdad.
"""
import sys
from dataclasses import asdict

sys.path.extend(sys.argv[1].split(":"))

import torch                                                                     # noqa: E402
from tabpfn.architectures import tabpfn_v3_5 as arq                              # noqa: E402
from tabpfn.checkpoint import save_as_safetensors                                # noqa: E402
from tabpfn.constants import ModelVersion                                        # noqa: E402
from tabpfn.inference_config import InferenceConfig                              # noqa: E402

torch.manual_seed(0)
config = arq.TabPFNV3p5Config(
    max_num_classes=10, num_buckets=100, embed_dim=32, nlayers=2, icl_num_heads=4,
    dist_embed_num_blocks=1, dist_embed_num_heads=4, dist_embed_num_inducing_points=8,
    feat_agg_num_blocks=1, feat_agg_num_heads=4, feat_agg_num_cls_tokens=2, decoder_num_heads=2,
    decoder_head_dim=16)
red = arq.get_architecture(config)
save_as_safetensors({
    "state_dict": red.state_dict(), "config": asdict(config), "architecture_name": "tabpfn_v3_5",
    "inference_config": asdict(InferenceConfig.get_default("multiclass", ModelVersion.V2_5))},
    sys.argv[2])
