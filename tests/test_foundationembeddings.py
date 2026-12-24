# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Foundation Embeddings: carpeta o tabla, imágenes raras, mapa, selección y lo que se guarda."""
import json
import os
import shutil
import time

import numpy as np

import _qt
from _util import carpeta, check, fin
from _modelos import fotos, ref, usa

from AnyQt.QtCore import QEvent, QPointF, Qt
from AnyQt.QtGui import QMouseEvent
from Orange.data import Domain, Table

from orangecontrib.orange_gualbe_fund import api, i18n, imagemap, images
from orangecontrib.orange_gualbe_fund.widgets import _imagemap
from orangecontrib.orange_gualbe_fund.widgets.owfoundationembeddings import OWFoundationEmbeddings


def da(w, datos=None, modelo=None):
    w.set_data(datos)
    w.set_model(modelo)
    w.handleNewSignals()
    return _qt.espera(w)


def elige(w, carpeta_):
    w._ask_folder = lambda: carpeta_
    w.folder_button.click()
    return _qt.espera(w)


def error(w):
    return str(w.Error.failure) if w.Error.failure.is_shown() else ""


def raton(m, tipo, x, y, boton=Qt.MouseButton.LeftButton, teclas=Qt.KeyboardModifier.NoModifier):
    p = QPointF(x, y)
    _qt.app.sendEvent(m, QMouseEvent(tipo, p, m.mapToGlobal(p), boton, boton, teclas))


def desde_carpeta():
    m = usa("dinov2-small")
    w, sale = _qt.abre(OWFoundationEmbeddings)
    check("Choose a folder" in w.note.text() and not w.go_button.isEnabled(), "sin nada, lo dice")
    base = fotos()
    check(elige(w, base) and not error(w), "elegir una carpeta con tildes y espacios")
    t = sale["embeddings"]
    check(len(t) == 12 and t.domain.class_var.values == ("gatos ñ", "perros") and
          [v.name for v in t.domain.attributes][:2] == ["dinov2-small 1", "dinov2-small 2"] and
          np.isfinite(t.X).all(), "una fila por imagen, la clase es la subcarpeta")
    check(sale["skipped"] is None and "12 images, 6 columns" in w.note.text() and
          "at random" in w.note.text(), "el parecido entre clases va con su referencia")
    check(w.color_combo.currentText() == "category" and "perros" in w.legend.text(),
          "colores por clase")
    veces = len(m.client.pedidos)
    w.method_combo.setCurrentIndex(1)
    w.method_combo.activated.emit(1)
    _qt.espera(w)
    check(w.layout_found.method == imagemap.TSNE and len(m.client.pedidos) == veces and
          sale["embeddings"] is t, "t-SNE sin volver a calcular la representación")
    w.color_combo.setCurrentIndex(0)
    w._other_color(0)
    check(w.color_by == "" and w.map.colors is None and "random" not in w.note.text(), "sin color")
    vacia = carpeta()
    elige(w, vacia)
    check("no images" in error(w) and sale["embeddings"] is None and w.found is None,
          "carpeta vacía: %s" % error(w))
    w._ask_folder = lambda: ""
    w.folder_button.click()
    check(w.path == vacia, "cancelar el diálogo no cambia nada")
    w.send_report()
    _qt.cierra(w)


def raras():
    from PIL import Image
    usa("dinov2-small")
    base = os.path.join(carpeta(), "raras é")
    os.makedirs(base)
    azar = np.random.default_rng(0)
    rgb = azar.integers(0, 255, (40, 60, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(os.path.join(base, "normal.jpg"))
    Image.fromarray(rgb[..., 0]).save(os.path.join(base, "gris á.png"))
    Image.fromarray(np.dstack([rgb, rgb[..., :1]])).save(os.path.join(base, "con alfa.png"))
    Image.new("RGB", (9000, 5000), (200, 30, 30)).save(os.path.join(base, "enorme.jpg"))
    with open(os.path.join(base, "rota.jpg"), "wb") as f:
        f.write(b"esto no es una foto")
    w, sale = _qt.abre(OWFoundationEmbeddings)
    elige(w, base)
    check(len(sale["embeddings"]) == 4 and not error(w), "gris, con transparencia y enorme")
    s = sale["skipped"]
    check(len(s) == 1 and "rota" in str(s[0]) and "problem" in s.domain and
          "not an image" in str(s[0]["problem"]) and "rota.jpg" in w.note.text(),
          "la rota sale aparte, con su causa")
    check(sale["embeddings"].domain.class_var is None and w.map.colors is None,
          "sin subcarpetas no hay clase")
    t = time.monotonic()
    mini = _imagemap.read_thumbnail(os.path.join(base, "enorme.jpg"))
    check(max(mini.width(), mini.height()) <= _imagemap.LARGEST and time.monotonic() - t < 2,
          "miniatura de la enorme")
    check(_imagemap.read_thumbnail(os.path.join(base, "rota.jpg")) is None, "y de la rota, nada")
    for f in ("normal.jpg", "gris á.png", "con alfa.png", "enorme.jpg"):
        os.remove(os.path.join(base, f))
    w.restart()
    _qt.espera(w)
    check("None of the images" in error(w) and sale["embeddings"] is None, "todas rotas: error")
    _qt.cierra(w)


def desde_tabla():
    m = usa("dinov2-small", "tabiclv2")
    datos = images.read_folder(fotos(n=3))
    w, sale = _qt.abre(OWFoundationEmbeddings)
    da(w, datos)
    check(len(sale["embeddings"]) == 6 and w.folder_button.isHidden() and
          "6 rows" in w.origin.text(), "una tabla con imágenes")
    otra = da(w, sale["embeddings"])
    nombres = [v.name for v in sale["embeddings"].domain.attributes]
    check(otra and len(nombres) == 12 and len(set(nombres)) == 12, "dos veces: nombres distintos")
    da(w, datos[:1])
    check(len(sale["embeddings"]) == 1 and w.layout_found is not None, "una sola imagen")
    da(w, datos[:0])
    check("no rows" in error(w), "0 filas")
    da(w, Table("iris"))
    check("no column with images" in error(w) and sale["embeddings"] is None, "sin imágenes")
    da(w, datos, ref(m, "tabiclv2"))
    check("representation" in error(w) and sale["embeddings"] is None, "un modelo de tablas")
    sin = datos.copy()
    with sin.unlocked(sin.metas):
        sin.metas[0, 1] = ""
        sin.metas[1, 1] = "no está.png"
    da(w, sin)
    check(len(sale["embeddings"]) == 4 and len(sale["skipped"]) == 2,
          "filas sin imagen o sin fichero")
    check(sale["embeddings"].metas[0, 1] == sin.metas[2, 1], "cada fila con su representación")
    esperado, _ = images.embed(ref(m, "dinov2-small"), images.paths(
        sale["embeddings"], images.find_variable(sale["embeddings"])))
    check(np.allclose(esperado, sale["embeddings"].X, atol=1e-6), "los números son los suyos")
    _qt.cierra(w)


def mapa():
    usa("dinov2-small")
    w, sale = _qt.abre(OWFoundationEmbeddings)
    elige(w, fotos(n=8))
    w.show()
    w.resize(900, 640)
    _qt.eventos(20)
    m, tope = w.map, time.monotonic() + 10
    m.grab()
    while time.monotonic() < tope and not all(m.files[i] in m.thumbnails.ready for i in m.placed):
        _qt.eventos(1)
        time.sleep(.005)
    check(m.placed and all(m.thumbnails.ready.get(m.files[i]) is not None for i in m.placed),
          "las miniaturas llegan")
    m.grab()
    cajas = [m._rect(i) for i in m.placed]
    check(not any(a.intersects(b) for k, a in enumerate(cajas) for b in cajas[:k]),
          "y no se tapan")
    i, tipo = m.placed[0], QEvent.Type
    x, y = m.at[i]
    raton(m, tipo.MouseButtonPress, x, y)
    raton(m, tipo.MouseButtonRelease, x, y)
    check(list(np.flatnonzero(m.selected)) == [i] and len(sale["selected"]) == 1 and
          sale["selected"].metas[0, 1] == sale["embeddings"].metas[i, 1] and
          "Selected: 1" in w.note.text(), "un clic elige la que se ve")
    m.grab()
    raton(m, tipo.MouseButtonPress, 1, 1)
    raton(m, tipo.MouseMove, m.width() / 2, m.height() - 1)
    raton(m, tipo.MouseButtonRelease, m.width() / 2, m.height() - 1)
    mitad = int((m.at[:, 0] <= m.width() / 2).sum())
    check(0 < mitad < 16 and len(sale["selected"]) == mitad, "un rectángulo elige las de dentro")
    ctrl = Qt.KeyboardModifier.ControlModifier
    raton(m, tipo.MouseButtonPress, 1, 1, teclas=ctrl)
    raton(m, tipo.MouseMove, m.width() - 1, m.height() - 1, teclas=ctrl)
    raton(m, tipo.MouseButtonRelease, m.width() - 1, m.height() - 1, teclas=ctrl)
    check(len(sale["selected"]) == 16 - mitad, "con Ctrl se invierte")
    m.select(np.zeros(16, dtype=bool))
    check(sale["selected"] is None, "nada elegido")
    antes = len(m.placed)
    m.zoom = 6.
    m._redo()
    m.grab()
    check(len(m.placed) <= antes and (m.at.max() > m.width()), "zoom")
    w.whole_button.click()
    check(m.zoom == 1, "ver todo")
    w.side_slider.setValue(24)
    m.grab()
    check(w.thumbnail == 24 and len(m.placed) >= antes, "más pequeñas, caben más")
    grande = np.random.default_rng(0).normal(size=(50000, 2))
    m.show_images(grande, [m.files[0]] * 50000, [""] * 50000)
    t = time.monotonic()
    m.grab()
    check(time.monotonic() - t < 1.5, "50.000 imágenes se dibujan en %.2f s" % (
        time.monotonic() - t))
    _qt.cierra(w)


def cuentas():
    azar = np.random.default_rng(0)
    x = np.vstack([azar.normal(0, 1, (30, 8)) + 6, azar.normal(0, 1, (30, 8)) - 6])
    y = np.repeat([0., 1.], 30)
    for metodo in (imagemap.PCA, imagemap.TSNE):
        a, b = (imagemap.layout(x, metodo) for _ in range(2))
        check(np.array_equal(a.points, b.points) and a.points.shape == (60, 2) and
              a.method == metodo, "%s: siempre el mismo mapa" % metodo)
    igual, al_azar = imagemap.agreement(a, y)
    check(igual == 1 and abs(al_azar - 29 / 59) < 1e-9, "clases separadas: 100 %% y %.2f" % al_azar)
    y[::2] = np.nan
    check(imagemap.agreement(a, y) is not None and imagemap.agreement(a, np.zeros(60)) is None,
          "clases que faltan, y una sola clase")
    check(imagemap.layout(x[:4], imagemap.TSNE).method == imagemap.PCA, "pocas para t-SNE: PCA")
    iguales = imagemap.layout(np.ones((12, 5)), imagemap.TSNE)
    check(np.isfinite(iguales.points).all() and iguales.kept == 0, "todas iguales")
    ancha = imagemap.components(x[:5], 2)[0]
    check(np.allclose(np.abs(ancha), np.abs(imagemap.components(
        np.hstack([x[:5], np.zeros((5, 1))]), 2)[0])), "más columnas que filas")


def guardado():
    m = usa("dinov2-small")
    base = fotos(n=2)
    w, _ = _qt.abre(OWFoundationEmbeddings)
    elige(w, base)
    ajustes = w.settingsHandler.pack_data(w)
    texto = json.dumps(ajustes, default=str)
    check(os.path.dirname(base) not in texto and ajustes["folder"]["name"] == "mis fotos",
          "la ruta no va en el flujo")
    _qt.cierra(w)
    w, sale = _qt.abre(OWFoundationEmbeddings, ajustes)
    _qt.espera(w)
    check(w.path == base and len(sale["embeddings"]) == 4, "en este ordenador se vuelve a abrir")
    _qt.cierra(w)
    os.remove(os.path.join(m.store.root, images.FOLDERS))
    w, sale = _qt.abre(OWFoundationEmbeddings, ajustes)
    check("choose it again" in error(w) and w.path is None, "en otro: %s" % error(w))
    _qt.cierra(w)
    dentro = images.remember_folder(base, os.path.dirname(base))
    os.remove(os.path.join(m.store.root, images.FOLDERS))
    nuevo = os.path.join(carpeta(), "otro sitio")
    shutil.copytree(os.path.dirname(base), nuevo)
    check(dentro["inside"] == "mis fotos" and
          images.recall_folder(dentro, nuevo) == os.path.join(nuevo, "mis fotos"),
          "si está junto al flujo, viaja con él")
    check(images.recall_folder(dict(dentro, inside="../../etc"), nuevo) is None,
          "y no se sale de su carpeta")
    w, _ = _qt.abre(OWFoundationEmbeddings, {"folder": {"name": 3}, "thumbnail": "x"})
    check(w.folder is None and w.thumbnail == 64, "ajustes estropeados")
    _qt.cierra(w)


def cambios():
    m = usa("dinov2-small")
    base = fotos(n=3)
    w, sale = _qt.abre(OWFoundationEmbeddings)
    m.client.tarda = 10
    w.use_folder(base)
    _qt.eventos(20)
    w.stop()
    check(w.task is None and w.found is None and sale["embeddings"] is None, "parar")
    w.restart()
    _qt.eventos(20)
    m.client.tarda = 0
    da(w, images.read_folder(fotos(("a", "b", "c"), 1)))
    check(len(sale["embeddings"]) == 3 and len(w.map.files) == 3, "otros datos a mitad")
    images.cache.clear()
    m.client.falla = api.WorkerError("The model failed: {}", "x")
    w.restart()
    _qt.espera(w)
    check("model failed" in error(w) and sale["embeddings"] is None, "un fallo, con su causa")
    m.client.falla, antes = None, images.BATCH
    images.BATCH, m.client.pedidos[:] = 2, []
    try:
        w.restart()
        _qt.espera(w)
    finally:
        images.BATCH = antes
    check([len(p[1]["paths"]) for p in m.client.pedidos] == [2, 1] and not error(w), "por tandas")
    images.cache.clear()
    m.client.tarda = 10
    w.restart()
    _qt.eventos(10)
    t = time.monotonic()
    _qt.cierra(w)
    check(time.monotonic() - t < 2, "cerrar a mitad no espera")
    m = usa(motor=api.MISSING)
    w, sale = _qt.abre(OWFoundationEmbeddings)
    w.use_folder(base)
    _qt.espera(w)
    check(not m.engine.llamadas and "not ready" in w.note.text() and
          not w.model_box.box.isHidden(), "sin motor: lo dice y no descarga nada")
    i18n.set_language("es")
    w.retranslate_dynamic()
    check("no está listo" in w.note.text(), "español")
    i18n.set_language("en")
    _qt.cierra(w)


def en_el_learner():
    """Lo que sale sirve para aprender con unas y predecir otras."""
    usa("dinov2-small")
    from Orange.classification import LogisticRegressionLearner
    w, sale = _qt.abre(OWFoundationEmbeddings)
    elige(w, fotos(n=6))
    modelo = LogisticRegressionLearner()(sale["embeddings"])
    nuevas = images.read_folder(fotos(n=2))
    da(w, nuevas.transform(Domain([], None, nuevas.domain.metas)))
    check(list(modelo(sale["embeddings"])) == list(nuevas.Y), "un modelo de Orange vale para otras")
    # Test & Score rechaza una tabla que solo lleve imágenes, y admite la que sale de aquí
    from Orange.widgets.evaluate.owtestandscore import OWTestAndScore
    from orangecontrib.orange_gualbe_fund.learner import FoundationLearner
    from orangecontrib.orange_gualbe_fund.widgets.owfoundationlearner import OWFoundationLearner
    solas = images.read_folder(fotos(n=6))
    da(w, solas)
    m = usa("dinov2-small")
    prueba, _ = _qt.abre(OWTestAndScore)
    prueba.set_train_data(solas)
    check(prueba.Error.train_data_error.is_shown(), "Orange no admite solas las imágenes")
    prueba.set_train_data(sale["embeddings"])
    prueba.insert_learner(0, FoundationLearner(ref(m, "dinov2-small")))
    prueba.handleNewSignals()
    fin_ = time.monotonic() + 30
    while prueba._OWTestAndScore__state.name == "Running" and time.monotonic() < fin_:
        _qt.eventos(1)
        time.sleep(.005)
    hecho = list(prueba.learners.values())[0].results
    check(hecho is not None and hecho.success and not hecho.value.failed[0] and
          (hecho.value.predicted[0] == hecho.value.actual).all(),
          "con sus números sí, y aprende de las imágenes")
    aprende, _ = _qt.abre(OWFoundationLearner)
    aprende.set_data(solas)
    aprende.handleNewSignals()
    _qt.espera(aprende)
    check("Foundation Embeddings" in str(aprende.Information.note), "Foundation Learner lo avisa")
    _qt.cierra(w, prueba, aprende)


if __name__ == "__main__":
    for parte in (desde_carpeta, raras, desde_tabla, mapa, cuentas, guardado, cambios,
                  en_el_learner):
        print("-", parte.__name__)
        parte()
    fin()
