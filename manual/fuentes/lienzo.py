# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Workflows de Orange de verdad, sin enseñar ventanas: crear, conectar, esperar y capturar.

Los ajustes y el idioma son temporales, el almacén de modelos es una copia que se borra al acabar
y la red está cortada. Se apoya en assets/ejemplos_lienzo.py, el de los workflows de ejemplo.
"""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time

os.environ["QT_QPA_PLATFORM"] = "cocoa" if sys.platform == "darwin" else "windows"
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(RAIZ, "assets"))
import ejemplos_lienzo as ejemplos  # noqa: E402

from AnyQt.QtCore import QPoint, QRectF, Qt
from AnyQt.QtGui import QColor, QImage, QPainter
from AnyQt.QtWidgets import QAbstractButton, QGroupBox, QWidget
from orangecanvas.document.editlinksdialog import EditLinksDialog
from orangecanvas.document.schemeedit import SchemeEditWidget
from orangecanvas.scheme import Scheme, SchemeLink, SchemeNode

from orangecontrib.orange_gualbe_fund import i18n, runtime
from orangecontrib.orange_gualbe_fund.core import files

app, EXCEPCIONES, mensajes = ejemplos.app, ejemplos.EXCEPCIONES, ejemplos.mensajes
i18n.write_help_pref = lambda lang: None
i18n.set_language("es", persist=False)
CAPTURAS = os.path.abspath(sys.argv[1])
TUTORIALES = ejemplos.CARPETA
os.makedirs(CAPTURAS, exist_ok=True)
DATA, MODELO = "Data", "Foundation Model"
TIPOS = {k: ejemplos.widget(c) for k, c in {
    "File": "OWFile", "Table": "OWTable", "Sampler": "OWDataSampler", "Rows": "OWSelectRows",
    "TS": "OWTestAndScore", "Pred": "OWPredictions", "CM": "OWConfusionMatrix",
    "GB": "OWGradientBoosting", "LR": "OWLogisticRegression", "ME": "OWModelExplorer",
    "FL": "OWFoundationLearner", "FF": "OWFoundationForecaster", "EM": "OWFoundationEmbeddings",
    "MD": "OWModelDesigner", "MT": "OWModelTrainer", "MR": "OWModelRegistry",
    "FE": "OWFoundationEvaluation"}.items()}


def _sin_red(*_, **__):
    raise OSError("este guion no usa la red")


socket.socket.connect = _sin_red


def almacen(origen=None):
    """Trabaja con una copia del almacén ``origen`` o, sin él, con uno vacío."""
    destino = os.path.join(ejemplos.temporal(), "orange_gualbe_fund")
    if origen is None:
        os.makedirs(destino)
    elif sys.platform != "darwin" or subprocess.run(["cp", "-Rc", origen, destino],
                                                    check=False).returncode:
        shutil.copytree(origen, destino, dirs_exist_ok=True)
    files.default_root = lambda: destino
    return destino


def termina():
    """Cierra el motor y sale; con 1 si algún widget ha fallado."""
    runtime.models().close()
    ejemplos.termina(1 if EXCEPCIONES else 0)


def pausa(s=.4):
    t = time.monotonic()
    while time.monotonic() - t < s:
        app.processEvents()
        time.sleep(.005)


class Flujo:
    def __init__(self):
        self.esquema, self.nodos = ejemplos._esquema(TUTORIALES), {}

    def pon(self, clave, tipo, titulo=None, **ajustes):
        self.nodos[clave] = SchemeNode(TIPOS[tipo], title=titulo or TIPOS[tipo].name,
                                       position=(150 + 90 * len(self.nodos), 150), properties=ajustes)
        self.esquema.add_node(self.nodos[clave])
        return self.w(clave)

    def w(self, clave):
        return self.esquema.widget_for_node(self.nodos[clave])

    def archivo(self, clave, nombre):
        """Un File con un conjunto de Orange o con uno de los ejemplos del add-on."""
        propio = os.path.exists(os.path.join(TUTORIALES, nombre))
        self.pon(clave, "File", **(ejemplos.datos_del_ejemplo if propio
                                   else ejemplos.datos_de_orange)(nombre))
        self.espera()

    def une(self, *enlaces):
        for de, salida, a, entrada in enlaces:
            de, a = self.nodos[de], self.nodos[a]
            self.esquema.add_link(SchemeLink(de, de.output_channel(salida), a,
                                             a.input_channel(entrada)))
        self.espera()

    def espera(self, segundos=1200, calma=.6):
        ejemplos.espera(self.esquema, segundos, calma)

    def salida(self, clave, canal):
        """Lo que sale de un widget; tiene que estar conectado a otro."""
        return next(v for e in self.esquema.links if e.source_node is self.nodos[clave]
                    and e.source_channel.name == canal
                    for v in self.esquema.signal_manager.link_contents(e).values())


def _oculta(w):
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    w.show()
    pausa(.3)


def foto(w, nombre, tam=None):
    """Captura del widget y, en un JSON, dónde está cada control (para rotular y recortar)."""
    _oculta(w)
    w.resize(*(tam or (w.sizeHint().width(), w.sizeHint().height())))
    pausa(.6)
    im = w.grab().toImage()
    im.save(os.path.join(CAPTURAS, nombre + ".png"))
    k, sitio = im.width() / w.width(), {}

    def apunta(clave, x):
        if x.isVisible() and x is not w:
            q = x.mapTo(w, QPoint(0, 0))
            sitio[clave] = [round(v * k) for v in (q.x(), q.y(), x.width(), x.height())]
    for clave, v in vars(w).items():
        if isinstance(v, QWidget):
            apunta(clave, v)
    for g in w.findChildren(QGroupBox):
        apunta("caja:" + g.title(), g)
    for b in w.findChildren(QAbstractButton):
        if b.text():
            apunta("boton:" + b.text(), b)
    with open(os.path.join(CAPTURAS, nombre + ".json"), "w", encoding="utf-8") as f:
        json.dump(sitio, f, ensure_ascii=False, indent=0)
    print("captura", nombre, im.width(), im.height(), flush=True)


def foto_enlaces(a, b, nombre, enlaces):
    """El cuadro de Orange para elegir conexiones."""
    d = EditLinksDialog()
    d.setNodes(a, b)
    d.setLinks([(a.output_channel(o), b.input_channel(i)) for o, i in enlaces])
    _oculta(d)
    d.adjustSize()
    pausa(.3)
    d.grab().toImage().save(os.path.join(CAPTURAS, nombre + ".png"))
    d.hide()


def dibuja(nombre, nodos, enlaces):
    """Un workflow como se ve en el lienzo. ``nodos`` = {clave: (tipo, x, y[, título])}."""
    s, n = Scheme(), {}
    for k, (tipo, x, y, *titulo) in nodos.items():
        n[k] = SchemeNode(TIPOS[tipo], title=titulo[0] if titulo else TIPOS[tipo].name,
                          position=(x + 300, y + 300))
        s.add_node(n[k])
    for a, o, b, i in enlaces:
        s.add_link(SchemeLink(n[a], n[a].output_channel(o), n[b], n[b].input_channel(i)))
    e = SchemeEditWidget()
    e.setRegistry(ejemplos.REGISTRO)
    e.setScheme(s)
    e.resize(1400, 900)
    _oculta(e)
    escena = e.scene()
    escena.clearSelection()
    pausa(.2)
    r = escena.itemsBoundingRect().adjusted(-6, -4, 6, 4)
    im = QImage(int(r.width() * 3), int(r.height() * 3), QImage.Format.Format_RGB32)
    im.fill(QColor("white"))
    p = QPainter(im)
    p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing
                     | QPainter.RenderHint.SmoothPixmapTransform)
    escena.render(p, QRectF(im.rect()), r)
    p.end()
    im.save(os.path.join(CAPTURAS, nombre + ".png"))
    e.hide()
    print("workflow", nombre, flush=True)


def limpio(html):
    return re.sub(r"\s+", " ", re.sub("<[^>]+>", " ", html)).strip()


def dato(combo, valor):
    """Elige en una lista desplegable por su dato, como si se pulsara."""
    i = combo.findData(valor)
    combo.setCurrentIndex(i)
    combo.activated.emit(i)
    pausa(.3)

