# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Los parámetros que calcula ``core/design.py``, contra las redes de verdad. Se lanza con los
paquetes del motor: ``verificar_entrenar.py formulas``."""
import json
import os
import random
import sys
import types

sys.path[:0] = [sys.argv[1]]
sys.dont_write_bytecode = True
RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "orangecontrib")
for nombre, ruta in (("orangecontrib", RAIZ),
                     ("orangecontrib.orange_gualbe_fund", os.path.join(RAIZ, "orange_gualbe_fund"))):
    paquete = types.ModuleType(nombre)               # sin pasar por el de Orange
    paquete.__path__ = [ruta]
    sys.modules[nombre] = paquete
import torch                                                                     # noqa: E402
from orangecontrib.orange_gualbe_fund.core import adapters, design as designs    # noqa: E402


def red(d):
    config = json.loads(json.dumps(d.config()))
    if d.kind == "table":
        from tabicl._model.tabicl import TabICL
        return TabICL(**config)
    return adapters.get(d.adapter)._net(config)      # pylint: disable=protected-access


random.seed(0)
casos = [designs.Design.new(k, s, t) for k, tipo in designs.KINDS.items() for s in designs.SIZES
         for t in tipo.tasks]
for k, tipo in designs.KINDS.items():
    for _ in range(25):
        d = designs.Design.new(k, task=random.choice(tipo.tasks)).change(
            **{f.key: random.choice(f.choices) for f in tipo.fields})
        if not d.problems():
            casos.append(d)
mal = 0
for d in casos:
    with torch.device("meta"):
        n = sum(p.numel() for p in red(d).parameters())
    if n != d.parameters:
        mal += 1
        print("MAL", d.kind, d.task, d.values, d.parameters, n)
print("%d redes, %d mal" % (len(casos), mal))
