# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Dibujos del manual: los workflows, los iconos, el esquema de la idea y el cuadro de ejemplos.

    python flujos.py CARPETA_DE_CAPTURAS        (con el Python de Orange, en macOS o Windows)
"""
import glob
import os

from lienzo import (CAPTURAS, DATA, MODELO, RAIZ, TIPOS, TUTORIALES, _oculta, almacen, dibuja,
                    ejemplos, foto_enlaces, pausa, termina)

from AnyQt.QtCore import QPointF, QRectF, Qt
from AnyQt.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from AnyQt.QtSvg import QSvgRenderer
from AnyQt.QtWidgets import QWidget
from orangecanvas.preview import previewdialog, previewmodel
from orangecanvas.registry import set_global_registry
from orangecanvas.scheme import SchemeNode

COLOR, SUAVE = "#C2417C", "#F8DCE8"
ICONOS = os.path.join(RAIZ, "orangecontrib", "orange_gualbe_fund", "widgets", "icons")
SUAVES = QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing


def icono(ruta):
    im = QImage(360, 360, QImage.Format.Format_ARGB32)
    im.fill(0)
    p = QPainter(im)
    p.setRenderHints(SUAVES)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(COLOR))
    p.drawEllipse(4, 4, 352, 352)
    QSvgRenderer(ruta).render(p, QRectF(62, 62, 236, 236))
    p.end()
    im.save(os.path.join(CAPTURAS, "icono_%s.png" % os.path.basename(ruta)[:-4]))


def letra(tam, negrita=False):
    f = QFont("Arial")
    f.setPixelSize(tam)
    f.setBold(negrita)
    return f


def esquema(nombre, cajas):
    """Cajas unidas por flechas: ``(título, texto, color)``."""
    ancho, alto, hueco, k = 246, 96, 40, 3
    im = QImage((len(cajas) * (ancho + hueco) - hueco + 8) * k, (alto + 8) * k,
                QImage.Format.Format_RGB32)
    im.fill(QColor("white"))
    p = QPainter(im)
    p.setRenderHints(SUAVES)
    p.scale(k, k)
    for i, (titulo, texto, color) in enumerate(cajas):
        x = 4 + i * (ancho + hueco)
        p.setPen(QPen(QColor(COLOR), 1.5))
        p.setBrush(QColor(color))
        p.drawRoundedRect(QRectF(x, 4, ancho, alto), 10, 10)
        p.setPen(QColor("white" if color == COLOR else "#1B1B1B"))
        for tam, negrita, y, t in ((20, True, 16, titulo), (16, False, 52, texto)):
            p.setFont(letra(tam, negrita))
            p.drawText(QRectF(x + 4, y, ancho - 8, 30), Qt.AlignmentFlag.AlignCenter, t)
        if i:
            p.setPen(QPen(QColor("#777777"), 2.5))
            y = 4 + alto / 2
            p.drawLine(QPointF(x - hueco + 7, y), QPointF(x - 12, y))
            p.setBrush(QColor("#777777"))
            p.drawPolygon(QPolygonF([QPointF(x - 14, y - 6), QPointF(x - 5, y), QPointF(x - 14, y + 6)]))
    p.end()
    im.save(os.path.join(CAPTURAS, nombre + ".png"))


def cuadro_de_ejemplos():
    """El cuadro Example Workflows de Orange, solo con los de este add-on."""
    set_global_registry(ejemplos.REGISTRO)
    d = previewdialog.PreviewDialog()
    d.setHeading("<h3>Example Workflows</h3>")
    rutas = sorted(glob.glob(os.path.join(TUTORIALES, "*.ows")))
    modelo = previewmodel.PreviewModel(d, items=[previewmodel.PreviewItem(path=r) for r in rutas])
    d.setModel(modelo)
    modelo.delayedScanUpdate()
    _oculta(d)
    d.resize(960, 640)
    pausa(3)
    d.setCurrentIndex(2)
    pausa(1)
    for nombre in ("path-label", "path-text"):     # la ruta de este ordenador no pinta nada aquí
        d.findChild(QWidget, nombre).hide()
    pausa(.3)
    d.grab().toImage().save(os.path.join(CAPTURAS, "ejemplos.png"))
    for w in d.findChildren(QWidget):
        w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    d.hide()
    print("cuadro de ejemplos", flush=True)


def main():
    almacen()
    for ruta in glob.glob(os.path.join(ICONOS, "*.svg")):
        icono(ruta)
    esquema("idea", (("Millones de ejemplos", "tablas, series, imágenes", SUAVE),
                     ("Modelo fundacional", "ya entrenado por otros", COLOR),
                     ("Tus datos", "pocos, y sin entrenar", "#FFD39F"),
                     ("Predicciones", "con su seguridad", SUAVE)))
    esquema("reparto", (("Aprender", "346 casas", SUAVE), ("Decidir cuándo parar", "58 casas", SUAVE),
                        ("Apartar", "102 casas: solo al final", "#FFD39F")))
    a, b = (SchemeNode(TIPOS[t]) for t in ("MT", "FE"))
    foto_enlaces(a, b, "enlaces", [("Held-out Data", DATA), (MODELO, MODELO)])
    cuadro_de_ejemplos()

    dibuja("wf_mapa", {
        "me": ("ME", 0, 150), "fl": ("FL", 230, 0), "ff": ("FF", 230, 100), "em": ("EM", 230, 200),
        "md": ("MD", 230, 320), "mt": ("MT", 400, 320), "mr": ("MR", 570, 320),
        "fe": ("FE", 740, 320)}, [
        *[("me", MODELO, k, MODELO) for k in ("fl", "ff", "em", "md")],
        ("md", "Model Design", "mt", "Model Design"),
        ("mt", MODELO, "mr", MODELO), ("mr", MODELO, "fe", MODELO)])
    dibuja("wf1", {"f": ("File", 0, 0), "me": ("ME", 170, 0)}, [("f", DATA, "me", DATA)])
    dibuja("wf2", {"f": ("File", 0, 60), "fl": ("FL", 180, 0), "gb": ("GB", 180, 130),
                   "ts": ("TS", 380, 60)},
           [("f", DATA, "fl", DATA), ("f", DATA, "ts", DATA), ("fl", "Learner", "ts", "Learner"),
            ("gb", "Learner", "ts", "Learner")])
    dibuja("wf3", {"f": ("File", 0, 0), "fe": ("FE", 200, 0)}, [("f", DATA, "fe", DATA)])
    dibuja("wf4", {"f": ("File", 0, 0), "ff": ("FF", 200, 0), "t": ("Table", 400, 0)},
           [("f", DATA, "ff", "Time series"), ("ff", "Forecast", "t", DATA)])
    dibuja("wf5", {"f": ("File", 0, 60), "ff": ("FF", 200, 0), "fe": ("FE", 200, 130)},
           [("f", DATA, "ff", "Time series"), ("f", DATA, "fe", DATA)])
    dibuja("wf6", {"em": ("EM", 0, 60), "s": ("Sampler", 190, 60), "lr": ("LR", 360, 0),
                   "p": ("Pred", 540, 60)},
           [("em", "Embeddings", "s", DATA), ("s", "Data Sample", "lr", DATA),
            ("s", "Remaining Data", "p", DATA), ("lr", "Model", "p", "Predictors")])
    dibuja("wf7", {"f": ("File", 0, 60), "mt": ("MT", 190, 60), "me": ("ME", 190, 190),
                   "fe": ("FE", 430, 60)},
           [("f", DATA, "mt", DATA), ("mt", "Held-out Data", "fe", DATA),
            ("mt", MODELO, "fe", MODELO), ("me", MODELO, "fe", MODELO)])
    dibuja("wf8", {"em": ("EM", 0, 60), "md": ("MD", 200, 0), "mt": ("MT", 400, 60)},
           [("em", "Embeddings", "md", DATA), ("em", "Embeddings", "mt", DATA),
            ("md", "Model Design", "mt", "Model Design")])
    dibuja("wf9", {"f": ("File", 0, 70), "a": ("MT", 190, 0, "Trainer A"),
                   "b": ("MT", 190, 140, "Trainer B"), "fe": ("FE", 410, 70), "mr": ("MR", 600, 70)},
           [("f", DATA, "a", DATA), ("f", DATA, "b", DATA), ("a", "Held-out Data", "fe", DATA),
            ("a", MODELO, "fe", MODELO), ("b", MODELO, "fe", MODELO)])


if __name__ == "__main__":
    main()
    termina()
