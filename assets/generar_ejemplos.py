# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.

"""Genera los workflows de ejemplo de Help → Example Workflows.

Uso, con el Python de Orange.app (la Orange más antigua que se use):
    python assets/generar_ejemplos.py [--imagenes CARPETA]

``--imagenes`` guarda además una captura del lienzo de cada uno (en macOS, con
``QT_QPA_PLATFORM=cocoa`` para que salga con la letra del sistema).

Cada add-on lleva al menos tres ejemplos, de menos a más, que entre todos usan todos sus
widgets. Los datos propios van junto a los .ows y se declaran en ``package-data``
(``datos_del_ejemplo``). El formato de ``EJEMPLOS`` está en ``ejemplos_lienzo.genera``.
"""
import os
import sys

from ejemplos_lienzo import abre, datos_de_orange, dibuja, genera, temporal, termina

from orangecontrib.orange_gualbe_fund.core import files

_VACIO = temporal()
files.default_root = lambda: _VACIO        # sin mirar los modelos que tenga este ordenador

EJEMPLOS = [
    # Los definitivos, de la fase 5. Ninguno puede necesitar el motor ni un modelo descargado.
    dict(
        fichero="1-explorar-modelos.ows",
        titulo="Foundation Models 1: qué modelos hay para mis datos",
        descripcion="Los modelos fundacionales que admiten una tabla, vistos y comparados.",
        nodos={
            "datos": ("OWFile", None, (100, 200), datos_de_orange("heart_disease.tab")),
            "explora": ("OWModelExplorer", None, (290, 200), {}),
            "tabla": ("OWTable", None, (480, 200), {}),
        },
        enlaces=[("datos", "Data", "explora", "Data"),
                 ("explora", "Catalogue", "tabla", "Data")],
        notas=[(180, 40, 260, 90, "Abre Model Explorer: las fichas sin atenuar son los modelos que "
                                  "admiten estos datos. Nada se descarga hasta que lo pidas.")]),
]


def main():
    imagenes = sys.argv[sys.argv.index("--imagenes") + 1] if "--imagenes" in sys.argv else None
    for ejemplo in EJEMPLOS:
        ruta = genera(ejemplo)
        print(os.path.basename(ruta), os.path.getsize(ruta), "bytes")
        if imagenes:
            esquema, _, segundos = abre(ruta)
            dibuja(esquema, os.path.join(imagenes, ejemplo["fichero"][:-4] + ".png"))
            print(f"  abierto en {segundos:.1f} s")
    termina()


if __name__ == "__main__":
    main()
