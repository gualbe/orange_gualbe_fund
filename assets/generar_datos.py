# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.

"""Genera los datos propios de los workflows de ejemplo, en la carpeta ``tutorials``.

Uso, con el Python de Orange.app:
    python assets/generar_datos.py

- ``drawings/``: 60 dibujos de cuatro clases, hechos aquí con formas sencillas. Cambian el sitio, el
  tamaño, el giro, los colores y el fondo, para que no baste con mirar los píxeles.
- ``shop-sales.tab``: ventas diarias **inventadas** de diez tiendas, con sus promociones. Las dos
  últimas semanas van sin ventas: son lo que hay que pronosticar.
- ``co2-mauna-loa.tab``: CO₂ mensual en Mauna Loa, 1958-2001. Son medidas de Keeling y Whorf (2004),
  de dominio público, que trae statsmodels por semanas.

Siempre salen iguales: las semillas están fijas.
"""
import datetime
import math
import os
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SALIDA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "orangecontrib", "orange_gualbe_fund", "tutorials")
LADO, CADA = 128, 15
PALETA = [(214, 69, 65), (52, 120, 190), (60, 150, 90), (235, 160, 40), (130, 85, 165),
          (70, 70, 80), (240, 235, 225), (225, 120, 150), (90, 180, 190), (150, 100, 60)]


def _pinta(clase, g):
    """Un dibujo de 512 px, que luego se reduce."""
    n = 512
    a, b = (np.array(PALETA[i]) * .45 + np.array([255, 255, 255]) * .55
            for i in g.choice(len(PALETA), 2, replace=False))
    t = np.linspace(0, 1, n)
    rampa = (t[:, None] * g.uniform(-1, 1) + t[None, :] * g.uniform(-1, 1))
    rampa = (rampa - rampa.min()) / (np.ptp(rampa) + 1e-9)
    fondo = Image.fromarray((a + (b - a) * rampa[..., None]).astype(np.uint8))
    color, otro, trazo = (PALETA[i] for i in g.choice(len(PALETA), 3, replace=False))
    capa = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d, w = ImageDraw.Draw(capa), int(g.integers(6, 13))
    x = lambda *p: [(n * u, n * v) for u, v in p]
    if clase == "cup":
        d.arc(x((.62, .36), (.86, .64)), 0, 360, fill=trazo, width=w * 3)
        d.polygon(x((.24, .3), (.72, .3), (.65, .74), (.31, .74)), fill=color, outline=trazo, width=w)
        d.ellipse(x((.24, .25), (.72, .36)), fill=otro, outline=trazo, width=w)
    elif clase == "fish":
        d.polygon(x((.28, .5), (.1, .32), (.1, .68)), fill=otro, outline=trazo, width=w)
        d.ellipse(x((.22, .33), (.88, .67)), fill=color, outline=trazo, width=w)
        d.polygon(x((.45, .34), (.6, .2), (.66, .35)), fill=otro, outline=trazo, width=w)
        d.ellipse(x((.72, .43), (.77, .48)), fill=trazo)
    elif clase == "house":
        d.rectangle(x((.25, .45), (.75, .8)), fill=color, outline=trazo, width=w)
        d.polygon(x((.18, .47), (.5, .18), (.82, .47)), fill=otro, outline=trazo, width=w)
        d.rectangle(x((.44, .58), (.56, .8)), fill=trazo)
        for q in (.3, .61):
            d.rectangle(x((q, .53), (q + .09, .62)), fill=otro, outline=trazo, width=w // 2)
    else:
        d.rectangle(x((.45, .55), (.55, .85)), fill=trazo)
        for u, v, r in ((.5, .32, .17), (.35, .45, .14), (.65, .45, .14), (.5, .5, .15)):
            d.ellipse(x((u - r, v - r), (u + r, v + r)), fill=color)
    escala, giro = g.uniform(.55, .95), g.uniform(-20, 20)
    lado = int(n * escala)
    capa = capa.rotate(giro, Image.Resampling.BICUBIC).resize((lado, lado), Image.Resampling.LANCZOS)
    if g.random() < .5:
        capa = capa.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    fondo.paste(capa, tuple(int(v) for v in g.integers(0, n - lado + 1, 2)), capa)
    im = fondo.resize((LADO, LADO), Image.Resampling.LANCZOS)
    ruido = np.asarray(im, dtype=float) + g.normal(0, 5, (LADO, LADO, 1))
    return Image.fromarray(np.clip(ruido, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.4))


def dibujos():
    carpeta = os.path.join(SALIDA, "drawings")
    shutil.rmtree(carpeta, ignore_errors=True)
    g = np.random.default_rng(11)
    for clase in ("cup", "fish", "house", "tree"):
        os.makedirs(os.path.join(carpeta, clase))
        for i in range(1, CADA + 1):
            _pinta(clase, g).save(os.path.join(carpeta, clase, "%s-%02d.jpg" % (clase, i)),
                                  quality=85)


def _tabla(nombre, cabecera, filas):
    with open(os.path.join(SALIDA, nombre), "w", encoding="utf-8", newline="\n") as f:
        for fila in (*cabecera, *filas):
            f.write("\t".join(fila) + "\n")


def tiendas(dias=364, futuro=14):
    g = np.random.default_rng(5)
    inicio = datetime.date(2025, 1, 6)                  # lunes
    filas = []
    for k in range(10):
        nivel, tendencia = g.uniform(60, 220), g.uniform(-.0004, .0014)
        semana = 1 + g.uniform(.05, .3) * np.array([-.7, -.9, -.4, 0., .8, 1.6, -.4]) \
            + g.normal(0, .03, 7)
        fase, anual, efecto = g.uniform(0, 2 * math.pi), g.uniform(.03, .12), g.uniform(.2, .5)
        promo, ruido = np.zeros(dias + futuro, bool), 0.
        while promo.sum() < .14 * len(promo):           # promociones de 3 a 7 días
            i = int(g.integers(0, len(promo) - 7))
            promo[i:i + int(g.integers(3, 8))] = True
        promo[dias + 3 + k % 4:dias + 7 + k % 4] = True
        for t in range(dias + futuro):
            ruido = .5 * ruido + g.normal(0, .05)
            v = nivel * (1 + tendencia * t) * semana[t % 7] * (
                1 + anual * math.sin(2 * math.pi * t / 365 + fase)) * (
                1 + efecto * promo[t]) * math.exp(ruido)
            filas.append(["Shop %02d" % (k + 1), str(inicio + datetime.timedelta(t)),
                          str(round(v)) if t < dias else "?", "yes" if promo[t] else "no"])
    _tabla("shop-sales.tab", [["shop", "date", "sales", "promotion"], ["d", "time", "c", "no yes"],
                              ["", "", "", ""]], filas)


def co2():
    from statsmodels.datasets import co2 as fuente
    semanas = fuente.load_pandas().data["co2"]
    # el primer mes tiene una sola semana, y el 1964 hay meses sin medir: se dejan vacíos
    meses = semanas.groupby([semanas.index.year, semanas.index.month]).mean()
    _tabla("co2-mauna-loa.tab", [["month", "co2"], ["time", "c"], ["", ""]],
           [["%d-%02d-01" % m, "?" if np.isnan(v) else "%.2f" % v] for m, v in meses.items()])


if __name__ == "__main__":
    dibujos()
    tiendas()
    co2()
    print(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(SALIDA) for f in fs
              if "pycache" not in r) // 1024, "KB")
