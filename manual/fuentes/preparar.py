# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Reúne en una carpeta el motor y los modelos libres que usan los ejercicios.

    python preparar.py ALMACÉN        (con el Python de Orange)

Descarga lo que falte, unos 750 MB la primera vez: es lo único del manual que usa la red de los
modelos. No toca el almacén del usuario.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets"))
import ejemplos_lienzo  # noqa: E402,F401  pylint: disable=wrong-import-position,unused-import

from orangecontrib.orange_gualbe_fund import api

MODELOS = "tabiclv2", "chronos-3-mini", "chronos-2-small", "dinov2-small"

models = api.Models(os.path.abspath(sys.argv[1]))
for clave in MODELOS:
    falta = api.pending(models, api.ModelRef.of_entry(models.catalog.get(clave)))
    if falta:
        print("Preparando", clave, flush=True)
        api.prepare(models, falta)
models.close()
ejemplos_lienzo.termina()
