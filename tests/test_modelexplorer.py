# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Model Explorer: filtros, elección, descarga, radiografía, búsqueda en vivo y prueba con datos."""
import threading
import time

import _qt
from _util import check, fin
from _falso import HuggingFace, Respuesta, ficha
from _modelos import espacio, usa

from AnyQt.QtCore import Qt
from AnyQt.QtWidgets import QDialog
from Orange.data import Table

from orangecontrib.orange_gualbe_fund import api, i18n
from orangecontrib.orange_gualbe_fund.core.catalog import RemoteFile
from orangecontrib.orange_gualbe_fund.core.http import Http
from orangecontrib.orange_gualbe_fund.widgets import _shared
from orangecontrib.orange_gualbe_fund.widgets.owmodelexplorer import LIVE, OWModelExplorer


def hasta(condicion, segundos=20):
    t = time.monotonic()
    while not condicion() and time.monotonic() - t < segundos:
        _qt.app.processEvents()
        time.sleep(.003)
    return condicion()


def visible(w):
    return not w.isHidden()


def con_datos(w, datos):
    w.set_data(datos)
    w.handleNewSignals()


def catalogo():
    m = usa("tabiclv2")
    w, sale = _qt.abre(OWModelExplorer)
    w.sent = None
    w.show_models()
    check(len(w.cards.cards.cards) == len(m.catalog) == len(sale["catalogue"]),
          "salen todos los modelos revisados, y en la tabla")
    t = sale["catalogue"]
    check(t.domain["research only"].values == ("no", "yes") and
          sum(t.get_column("downloaded")) == 1, "la tabla dice cuáles son restringidos y están")
    w._filter_set("data_filter", api.SERIES)
    check({c.entry.data for c in w.cards.cards.cards} == {api.SERIES}, "filtro por dato")
    w._filter_set("licence_filter", "restricted")
    check([c.key for c in w.cards.cards.cards] == ["timesfm-3"] and len(sale["catalogue"]) == 1,
          "y por licencia")
    w._filter_set("licence_filter", "")
    w._filter_set("data_filter", "")
    w._filter_set("task_filter", api.ZERO_SHOT)
    check([c.key for c in w.cards.cards.cards] == ["siglip2-base"], "por tarea")
    w._filter_set("task_filter", "")
    w.search_edit.setText("chronos MINI")
    check([c.key for c in w.cards.cards.cards] == ["chronos-3-mini"], "por palabras")
    w.search_edit.setText("nada de nada")
    check(not w.cards.cards.cards and sale["catalogue"] is None, "ninguno")
    w.search_edit.setText("")
    w._filter_set("only_here", True)
    check([c.key for c in w.cards.cards.cards] == ["tabiclv2"], "ya descargados")
    w._filter_set("only_here", False)
    from orangecontrib.orange_gualbe_fund.core import setup
    antes, setup.total_memory = setup.total_memory, lambda: 3 * 2 ** 30
    w._filter_set("only_fitting", True)
    pocos = [c.key for c in w.cards.cards.cards]
    check(0 < len(pocos) < len(m.catalog) and "tabfm-1.1" not in pocos, "cabe en mi ordenador")
    w._filter_set("only_fitting", False)
    w._picked("tabfm-1.1")
    check("of memory" in w.details.text(), "y si no cabe, la ficha lo dice")
    setup.total_memory = antes
    w._picked("chronos-3-mini")
    check(sale["model"].key == "chronos-3-mini", "se envía el elegido aunque no esté descargado")
    ajustes = w.settingsHandler.pack_data(w)
    check(ajustes["chosen_model"]["key"] == "chronos-3-mini" and
          m.store.root not in str(ajustes) and len(str(ajustes)) < 2500, "ajustes pequeños")
    _qt.cierra(w)
    w, sale = _qt.abre(OWModelExplorer, ajustes)
    w.send_model()
    check(w.cards.chosen == "chronos-3-mini" and sale["model"].key == "chronos-3-mini" and
          not m.bajadas, "al reabrir el flujo sigue elegido, y no descarga nada")
    _qt.cierra(w)
    w, _ = _qt.abre(OWModelExplorer, dict(ajustes, chosen_model={"x": 1}, data_filter="audio"))
    check(w.chosen_model is None and w.data_filter == "",
          "ajustes que no se reconocen: por defecto")
    _qt.cierra(w)


def datos():
    m = usa("tabiclv2", "chronos-3-mini")
    w, sale = _qt.abre(OWModelExplorer)
    w._picked("tabiclv2")
    check(not visible(w.try_button), "sin datos no hay nada que probar")
    con_datos(w, Table("heart_disease"))
    buenos = [c.key for c in w.cards.cards.cards if c.fits[0]]
    check("tabiclv2" in buenos and "chronos-3-mini" not in buenos and "dinov2-small" not in buenos
          and w.cards.cards.cards[0].fits[0], "dice qué modelos los admiten, y van primero")
    check(visible(w.try_button) and w.try_button.isEnabled(), "ofrece probarlo")
    w.try_model()
    check(not w.try_button.isEnabled() and visible(w.trial_note), "mientras, lo dice")
    check(hasta(lambda: w.task is None) and "Logistic regression" in w.trial_note.text() and
          "most frequent" in w.trial_note.text(), "el resultado sale junto a las referencias")
    w._picked("chronos-3-mini")
    check(not visible(w.trial_note) and not visible(w.try_button) and
          "Not for your data" in w.details.text(), "otro modelo: no hereda el resultado")
    w._picked("tabiclv2")
    check(visible(w.trial_note), "y al volver sigue ahí")
    con_datos(w, Table("iris"))
    check(not visible(w.trial_note), "con otros datos, el resultado viejo desaparece")
    # cambiar de datos a mitad
    m.client.tarda = 10
    w.try_model()
    hasta(lambda: len(m.client.pedidos) > 5)
    con_datos(w, None)
    check(w.task is None and not w.trying and not visible(w.trial_note),
          "quitar los datos a mitad para el cálculo")
    con_datos(w, Table("iris"))
    w.try_model()
    w._picked("chronos-3-mini")
    check(w.task is None and not w.trying, "elegir otro modelo, también")
    m.client.tarda, m.client.falla = 0, api.WorkerDied(
        "The engine closed unexpectedly ({}). Try again: it starts by itself.", "9")
    w._picked("tabiclv2")
    w.try_model()
    check(hasta(lambda: w.task is None) and "closed unexpectedly" in w.trial_note.text() and
          "%" not in w.trial_note.text(), "motor muerto: se enseña la causa, no un 0")
    m.client.falla = None
    w.try_model()
    check(hasta(lambda: w.task is None) and "Logistic" in w.trial_note.text(), "y se repite bien")
    una = Table("iris")[:50]
    con_datos(w, una)
    w.try_model()
    check(hasta(lambda: w.task is None) and "same class" in w.trial_note.text(), "una sola clase")
    m.client.tarda = 10
    con_datos(w, Table("iris"))
    w.try_model()
    hasta(lambda: w.task is not None)
    t = time.monotonic()
    _qt.cierra(w)
    check(time.monotonic() - t < 2, "cerrar a mitad no espera")


def descargar():
    m = usa()
    w, sale = _qt.abre(OWModelExplorer)
    w._picked("tabiclv2")
    caja = w.box
    m.pausa = 100
    caja.go()
    hasta(lambda: caja.working and caja._place is not None)
    w._picked("dinov2-small")
    check(caja.working and w.box is not caja, "mirar otro no para la descarga")
    w._picked("tabiclv2")
    check(w.box is caja, "y al volver se ve su progreso")
    check(hasta(lambda: caja.ready) and visible(w.delete_button) and
          next(c for c in w.cards.cards.cards if c.key == "tabiclv2").here, "acaba y se marca")
    otro, sale2 = _qt.abre(OWModelExplorer)
    otro._picked("tabiclv2")
    w.really_delete(w.current())
    check(not m.store.versions() and not visible(otro.delete_button),
          "borrar: los demás widgets se enteran")
    _qt.cierra(otro)
    m.pausa = 1000
    w.box.go()
    hasta(lambda: w.box.working)
    _qt.cierra(w)
    check(not m.store.versions(), "cerrar a mitad de la descarga no deja un modelo a medias")


def dentro():
    usa("tabiclv2")
    w, _ = _qt.abre(OWModelExplorer)
    w._picked("tabiclv2")
    (_, a, filas), = w.anatomy.parts
    check([f[:2] for f in filas] == [("layer.*", 2), ("head", 1)],
          "radiografía de uno descargado, del disco: %s" % [f[0] for f in filas])
    w.anatomy.resize(300, 200)
    check(not w.anatomy.grab().isNull() and w.anatomy._tip(filas[0]).startswith("<b>"),
          "se dibuja y da detalles")
    w._picked("dinov2-small")
    check(visible(w.inside_button) and not w.anatomy.parts, "uno sin descargar: con un botón")
    _qt.cierra(w)


def en_vivo():
    T = api.PIPELINES
    hf = HuggingFace([ficha("chat/%d" % i, "text-generation", 10 ** 6) for i in range(200)] + [
        ficha("gente/%s-%d" % (t, i), t, 1000 * i + n) for n, t in enumerate(T) for i in range(150)]
        + [ficha("timm/uno", "image-classification", 10 ** 5, "timm"),
           ficha("timm/cerrado", "image-classification", 10 ** 5, "timm", gated="manual"),
           ficha("gente/sin-licencia", "image-classification", 10 ** 5 + 1, tags=[]),
           ficha("timm/lejos", "image-classification", 3, "timm")])
    m = usa(http=Http(hf))
    w, sale = _qt.abre(OWModelExplorer)
    filas = lambda: [r["repo"] for r in w.table.rows_model.rows]
    w.tabs.setCurrentIndex(LIVE)
    check(not hf.pedidas and not w.filters.isEnabled() and "are not sent" in w.live_note.text()
          and not visible(w.more_button), "abrir la pestaña no usa la red")
    w.live_edit.setText("nada")
    w.live_edit.setText("")
    w.usable_check.setChecked(True)
    w.usable_check.setChecked(False)
    check(not hf.pedidas, "ni escribir, ni la casilla")
    w.search_live()
    check(hasta(lambda: w.task is None) and len(filas()) == 600 and len(hf.pedidas) == 6,
          "al pulsar, sí, y sin palabras salen 100 de cada tarea: %s" % _qt.mensajes(w))
    check("600 of the 600" in w.live_note.text() and "has more" in w.live_note.text() and
          visible(w.more_button), "dice cuántos se ven y que hay más")
    check(not any("heart" in u or m.store.root in u for u, _ in hf.pedidas),
          "sin datos del usuario")
    w.table.select_keys(["gente/sin-licencia"])
    w._live_chosen()
    check("Unknown licence" in w.details.text() and sale["model"] is None,
          "sin licencia conocida: lo dice")

    # los siguientes, sin moverse del sitio
    w.show()
    w.resize(1000, 600)
    _qt.eventos()
    w.table.select_keys(["gente/%s-70" % T[2]])
    w._live_chosen()
    w.table.scrollTo(w.table.rows_model.index(300, 0), w.table.ScrollHint.PositionAtTop)
    _qt.eventos()
    arriba = filas()[w.table.rowAt(0)]
    w.search_more()
    check(hasta(lambda: w.task is None) and len(filas()) == 904 and len(hf.pedidas) == 12 and
          not visible(w.more_button) and "no more" in w.live_note.text(),
          "«More models» trae los que faltan y se va: %d" % len(filas()))
    _qt.eventos()
    check(filas()[w.table.rowAt(0)] == arriba and w.table.selected_keys() == [
        "gente/%s-70" % T[2]], "sin perder la elegida ni el sitio")

    # la casilla
    w.usable_check.setChecked(True)
    check(filas() == ["timm/uno", "timm/lejos"] and not w.table.selected_keys() and
          "2 of the 904" in w.live_note.text() and "few of them" in w.live_note.text() and
          visible(w.all_button) and "Choose a model" in w.details.text() and len(hf.pedidas) == 12,
          "solo los que se pueden usar: se dice que son pocos")
    w.all_button.click()
    check(len(filas()) == 904 and not w.usable_check.isChecked() and not visible(w.all_button),
          "y se pueden ver todos")
    w.live_combo.setCurrentIndex(1)
    w.live_combo.activated.emit(1)
    w.usable_check.setChecked(True)
    w.search_live()
    check(hasta(lambda: w.task is None) and not filas() and "cannot use any" in w.live_note.text()
          and "Ask for more" in w.live_note.text() and len(hf.pedidas) == 13,
          "si no queda ninguno, lo dice y ofrece pedir más")
    w.usable_check.setChecked(False)
    w.live_combo.setCurrentIndex(0)
    w.live_combo.activated.emit(0)

    # una tarea que falla, y el límite de peticiones
    hf.fallan = {T[3]: Respuesta(429, cabeceras={"RateLimit": '"api";r=0;t=100'})}
    w.search_live()
    check(hasta(lambda: w.task is None) and len(filas()) == 500 and not w.Error.active and
          "Images: classification)" in w.live_note.text() and "in 2 min" in w.live_note.text() and
          visible(w.more_button), "una tarea que falla no quita las demás, y se dice")
    hf.fallan = dict.fromkeys(T, hf.fallan[T[3]])
    w.search_more()
    check(hasta(lambda: w.task is None) and len(filas()) == 500 and
          "Too many requests" in str(_qt.mensajes(w)), "con el límite, se conserva lo que había")
    hf.fallan = {}
    hf.modelos = []
    w.search_live()
    check(hasta(lambda: w.task is None) and "no model that fits" in w.live_note.text() and
          not visible(w.more_button), "ninguno")
    hf.fallan = {T[0]: Respuesta(400)}
    w.search_live()
    check(hasta(lambda: w.task is None) and "that did answer" in w.live_note.text() and
          visible(w.more_button), "ninguno, pero falta por preguntar")

    # parar
    hf.fallan, espera, pide = {}, threading.Event(), hf.request
    hf.request = lambda *a, **k: (espera.wait(5), pide(*a, **k))[1]
    w.search_live()
    _qt.eventos()
    t = time.time()
    w.stop_button.click()
    check(w.task is None and time.time() - t < .5 and w.live_button.isEnabled(), "se puede parar")
    espera.set()
    hf.request = pide

    def corta(*_, **__):
        raise api.Unreachable("huggingface.co")
    m.http.session.request = corta
    w.search_live()
    check(hasta(lambda: w.task is None) and _qt.mensajes(w), "sin red: %s" % _qt.mensajes(w))
    w.tabs.setCurrentIndex(0)
    _qt.cierra(w)


def columnas():
    """Tamaño y fecha en la búsqueda en vivo."""
    pesos = [{"rfilename": "model.safetensors"}]
    hf = HuggingFace([
        ficha("timm/medio", "image-classification", 50, "timm", siblings=pesos,
              safetensors={"totalFileSize": 3 * 10 ** 8}),
        ficha("timm/grande", "image-classification", 40, "timm", siblings=pesos,
              safetensors={"totalFileSize": 2 * 10 ** 9}, lastModified="2026-05-06T07:00:00.000Z"),
        ficha("timm/nada", "image-classification", 30, "timm", siblings=pesos, lastModified=None),
        ficha("timm/inseguro", "image-classification", 20, "timm",
              siblings=[{"rfilename": "pytorch_model.bin"}]),
        ficha("timm/peque", "image-classification", 10, "timm", siblings=pesos,
              safetensors={"totalFileSize": 9 * 10 ** 6})])
    usa(http=Http(hf))
    w, _ = _qt.abre(OWModelExplorer)
    w.tabs.setCurrentIndex(LIVE)
    w.search_live()
    hasta(lambda: w.task is None)
    modelo = w.table.rows_model
    titulos = [c.title for c in modelo.columns]
    check(titulos[:6] == ["Model", "Usable", "Task", "Area", "Size", "Updated"],
          "a la vista: %s" % titulos)

    def celda(repo, titulo, papel=Qt.ItemDataRole.DisplayRole):
        n = [r["repo"] for r in modelo.rows].index(repo)
        return modelo.data(modelo.index(n, titulos.index(titulo)), papel)

    def orden(titulo, sentido):
        w.table.sortByColumn(titulos.index(titulo), sentido)
        return [r["repo"][5:] for r in modelo.rows]
    ayuda = Qt.ItemDataRole.ToolTipRole
    check((celda("timm/medio", "Size"), celda("timm/grande", "Size")) == ("300 MB", "2.0 GB") and
          "Approximate" in celda("timm/medio", "Size", ayuda), "en MB o GB, y es aproximado")
    check(celda("timm/nada", "Size") == "–" and "does not give" in celda(
        "timm/nada", "Size", ayuda) and celda("timm/nada", "Updated") == "–",
          "sin dato, un guion y el motivo")
    sube, baja = Qt.SortOrder.AscendingOrder, Qt.SortOrder.DescendingOrder
    check(orden("Size", sube)[:3] == ["peque", "medio", "grande"] and
          orden("Size", baja)[:3] == ["grande", "medio", "peque"],
          "ordena por bytes, y los que no lo dicen van al final en los dos sentidos")
    check(orden("Updated", baja)[0] == "grande" and orden("Updated", sube)[-1] == "nada",
          "y por fecha")
    check(celda("timm/inseguro", "Usable") == "Unsafe" and
          ".safetensors" in celda("timm/inseguro", "Usable", ayuda), "sin formato seguro")
    w.usable_check.setChecked(True)
    check("timm/inseguro" not in [r["repo"] for r in modelo.rows] and len(modelo.rows) == 4,
          "y no está entre los que se pueden usar")

    # al mirar por dentro se sabe el exacto
    orden("Size", baja)
    w.table.select_keys(["timm/medio"])
    w._live_chosen()
    ficha_ = api.Entry("timm/medio", "medio", "timm", api.IMAGE, (api.EMBEDDING,), "timm/medio",
                       "a" * 40, (RemoteFile("model.safetensors", 4 * 10 ** 8, "1" * 64),),
                       api.Licence("mit", "MIT", "", False), "timm", reviewed=False)
    w._seen((ficha_, {}))
    check(celda("timm/medio", "Size") == "400 MB" and "Exact" in celda("timm/medio", "Size", ayuda)
          and w.current() is ficha_ and w.table.selected_keys() == ["timm/medio"],
          "después de mirarlo, el exacto")
    w.search_live()
    hasta(lambda: w.task is None)
    check(celda("timm/medio", "Size") == "400 MB", "también en la búsqueda siguiente")
    _qt.cierra(w)


def para_que():
    """Tareas y áreas en la búsqueda en vivo."""
    T = api.PIPELINES
    indice = [{"results": [{"dataset": {"name": "<b>GIFT</b>"}}]}]
    m = usa(http=Http(HuggingFace([
        ficha("a/ambas", T[0], 90, tags=[T[0], T[1], "Finance"], **{"model-index": indice}),
        ficha("a/una", T[0], 80), ficha("a/mezcla", T[1], 75, tags=[T[2]]),
        ficha("timm/foto", T[3], 70, "timm", tags=["timm"]),
        ficha("Prior-Labs/tabpfn_3", T[0], 60, tags=[T[0], "medical"])])))
    w, _ = _qt.abre(OWModelExplorer)
    w.tabs.setCurrentIndex(LIVE)
    w.search_live()
    hasta(lambda: w.task is None)
    modelo, ayuda = w.table.rows_model, Qt.ItemDataRole.ToolTipRole
    titulos = [c.title for c in modelo.columns]
    filas = lambda: [r["repo"] for r in modelo.rows]

    def celda(repo, titulo, papel=Qt.ItemDataRole.DisplayRole):
        return modelo.data(modelo.index(filas().index(repo), titulos.index(titulo)), papel)
    check([celda(r, "Task") for r in filas()] == [
        "Tables: classif. and regr.", "Tables: classification",
        "Tables: regression; Series: forecasting", "Images: classification",
        "Tables: classif. and regr."], "las tareas: %s" % [celda(r, "Task") for r in filas()])
    check("Tables: classification and regression" in celda("a/ambas", "Task", ayuda) and
          "authors declare" in celda("a/una", "Task", ayuda) and
          "Reviewed" in celda("Prior-Labs/tabpfn_3", "Task", ayuda) and
          "representation" in celda("timm/foto", "Task", ayuda), "y de dónde salen")
    check([celda(r, "Area") for r in filas()[:4]] == ["Finance", "–", "–", "General"] and
          celda("Prior-Labs/tabpfn_3", "Area").startswith("General, Health, Biology"), "las áreas")
    check("in its labels" in celda("a/ambas", "Area", ayuda) and "do not declare" in celda(
        "a/una", "Area", ayuda) and "By its family" in celda("timm/foto", "Area", ayuda) and
          "Reviewed" in celda("Prior-Labs/tabpfn_3", "Area", ayuda), "y de dónde salen")
    check("report results on: &lt;b&gt;GIFT" in celda("a/ambas", "Area", ayuda),
          "los resultados, como de sus autores, y sin interpretar lo que venga escrito")
    w.table.select_keys(["a/ambas"])
    w._live_chosen()
    check("Tables: classification and regression" in w.details.text() and
          "Area: Finance" in w.details.text(), "también en la ficha")

    # el filtro de área, sin red
    pedidas = len(m.http.session.pedidas)
    elige = lambda a: (w.area_combo.setCurrentIndex(w.area_combo.findData(a)),
                       w.area_combo.activated.emit(w.area_combo.currentIndex()))
    elige("finance")
    check(filas() == ["a/ambas", "Prior-Labs/tabpfn_3"] and "2 of the 5" in w.live_note.text() and
          "Few of them" in w.live_note.text() and visible(w.all_button), "por área")
    w.usable_check.setChecked(True)
    check(filas() == ["Prior-Labs/tabpfn_3"], "y los que se pueden usar")
    elige("transport")
    check(not filas() and "None of them" in w.live_note.text(), "ninguno")
    w.all_button.click()
    check(len(filas()) == 5 and not w.live_area and not w.area_combo.currentIndex() and
          not w.usable_check.isChecked() and len(m.http.session.pedidas) == pedidas,
          "se pueden ver todos, y nada de esto usa la red")
    w.table.select_keys(["a/ambas"])
    w._live_chosen()
    i18n.set_language("es")
    w.retranslate_dynamic()
    check(celda("a/ambas", "Task") == "Tablas: clasif. y regr." and celda("a/ambas", "Area") ==
          "Finanzas" and "Área: Finanzas" in w.details.text(), "en español")
    i18n.set_language("en")

    # los revisados que hacen la tarea y no la declaran
    check("reviewed models, these" not in w.live_note.text(), "con «Any task» no hace falta")
    w.live_combo.setCurrentIndex(w.live_combo.findData(T[1]))
    w.live_combo.activated.emit(w.live_combo.currentIndex())
    check("reviewed models, these" not in w.live_note.text(), "ni antes de buscar")
    w.search_live()
    hasta(lambda: w.task is None)
    nota = w.live_note.text()
    check("Prior-Labs/tabpfn_3" not in filas() and "href='tabpfn-3'>TabPFN-3</a>" in nota,
          "TabPFN no declara regresión, y se dice que la hace")
    elige("energy")
    check("reviewed models, these" not in w.live_note.text(), "siguiendo el filtro de área")
    elige("health")
    check("TabPFN-3</a>" in w.live_note.text() and "TabICL" not in w.live_note.text(), "solo esos")
    w.search_edit.setText("chronos")
    pedidas = len(m.http.session.pedidas)
    w.live_note.linkActivated.emit("tabpfn-3")
    check(w.tabs.currentIndex() == 0 and w.current().key == "tabpfn-3" and not w.search_text and
          len(m.http.session.pedidas) == pedidas, "el enlace lleva a su ficha, sin red")
    check("Tables: classification and regression" in w.details.text() and
          "Area: General, Health" in w.details.text(), "y en la ficha de los revisados")
    _qt.cierra(w)


def botones():
    """«Download and use» y «Look inside» en la búsqueda en vivo: los dos, y cada uno por su lado."""
    F, IMG = "image-feature-extraction", "image-classification"
    pesos = [{"rfilename": "model.safetensors"}]
    MB = 10 ** 6

    def foto(repo, n, tam=5 * MB, **mas):
        return ficha(repo, IMG, n, "timm", siblings=pesos,
                     **{**({"safetensors": {"totalFileSize": tam}} if tam else {}), **mas})
    hf = HuggingFace([
        foto("timm/uno", 90), foto("timm/dos", 89), foto("timm/tres", 88), foto("timm/sin", 87, None),
        foto("timm/crece", 86), foto("timm/lic", 85, tags=[IMG, "license:other"]),
        foto("timm/pide", 84, gated="manual"),
        ficha("timm/malo", IMG, 83, "timm", siblings=[{"rfilename": "pytorch_model.bin"}]),
        ficha("raro/otro", F, 82, "cosa", siblings=pesos), foto("timm/lic2", 81, tags=[IMG]),
        ficha("Prior-Labs/tabpfn_3", "tabular-classification", 60),
        ficha("facebook/dinov2-small", F, 50, "transformers", siblings=pesos)])
    hf.pesos = {"timm/crece": 80 * MB}
    m = usa(http=Http(hf))
    w, sale = _qt.abre(OWModelExplorer)
    w.tabs.setCurrentIndex(LIVE)
    check("until you choose" in w.sent_note.text(), "sin elegir, dice que no se envía nada")
    w.search_live()
    hasta(lambda: w.task is None)

    def elige(repo):
        w.table.select_keys([repo])
        w._live_chosen()

    def quieta():
        return hasta(lambda: not w.box.working)

    def ve():
        return visible(w.go_button), visible(w.pause_button), visible(w.inside_button)
    fichas = lambda: sum("blobs" in u for u, _ in hf.pedidas)
    antes = api.anatomy
    api.anatomy = lambda http, entry, stop=None: {}
    respuestas, vistas = [], []
    exec_ = _shared.LicenceDialog.exec
    _shared.LicenceDialog.exec = lambda d: (vistas.append(d), respuestas.pop(0))[1]
    try:
        # descargar sin mirar
        elige("timm/uno")
        check(ve() == (True, False, True) and w.go_button.text() == "Download and use" and
              w.inside_button.text() == "Look inside" and "about 5.0 MB" in w.box.note.text() and
              "until it is downloaded" in w.sent_note.text() and not fichas(),
              "los dos botones y el tamaño, sin preguntar nada: %s" % w.box.note.text())
        w.go_button.click()
        check(ve() == (False, True, True) and w.inside_button.isEnabled(), "trabajando: pausa")
        check(quieta() and hasta(lambda: sale["model"] is not None) and
              sale["model"].name == "uno" and fichas() == 1 and m.bajadas == ["timm/uno"] and
              ve() == (False, False, False) and "It is being sent" in w.sent_note.text() and
              not w.arrived, "un clic: ficha, descarga y se envía")

        # mirar sin descargar
        elige("timm/dos")
        check(sale["model"] is None, "otro sin descargar: no se envía nada")
        w.inside_button.click()
        check(hasta(lambda: w.look.task is None) and m.bajadas == ["timm/uno"] and
              ve() == (True, False, False) and "downloads 5.0 MB" in w.box.note.text() and
              sale["model"] is None, "mirar no descarga, y se sigue pudiendo descargar")
        w.go_button.click()
        check(quieta() and hasta(lambda: sale["model"] is not None) and fichas() == 2,
              "mirar y descargar: la ficha no se pide otra vez")

        # los dos a la vez, en los dos órdenes
        for repo, primero, segundo in (("timm/tres", w.go_button, w.inside_button),
                                       ("timm/sin", w.inside_button, w.go_button)):
            elige(repo)
            hf.deja = threading.Event()
            primero.click()
            segundo.click()
            check(w.box.working and w.look.task is not None, "los dos trabajan a la vez")
            hf.deja.set()
            hf.deja = None
            check(quieta() and hasta(lambda: w.look.task is None), "y acaban los dos")
            if repo == "timm/tres":
                check(hasta(lambda: sale["model"] is not None and sale["model"].name == "tres") and
                      m.bajadas[-1] == repo, "sin estorbarse")
        # sin tamaño en la lista
        check(w.box.asking == "size" and "did not say its size" in w.box.note.text() and
              "downloads 5.0 MB" in w.box.note.text() and "timm/sin" not in m.bajadas and
              ve()[0], "sin tamaño en la lista: lo enseña y espera")
        w.go_button.click()
        check(quieta() and hasta(lambda: sale["model"] is not None) and m.bajadas[-1] == "timm/sin",
              "y con otro clic, descarga")
        elige("timm/crece")
        w.go_button.click()
        check(quieta() and w.box.asking == "size" and "bigger than the list said (5.0 MB)" in
              w.box.note.text() and "80 MB" in w.box.note.text() and "timm/crece" not in m.bajadas,
              "mucho más grande de lo que decía: también")

        # condiciones: rechazadas y aceptadas
        elige("timm/lic")
        check("terms of use" in w.box.note.text(), "avisa de que tiene condiciones")
        respuestas.append(QDialog.DialogCode.Rejected)
        w.go_button.click()
        check(quieta() and hasta(lambda: len(vistas) == 1) and "timm/lic" not in m.bajadas and
              ve()[0] and sale["model"] is None, "rechazadas: no se descarga ni se envía")
        respuestas.append(QDialog.DialogCode.Accepted)
        w.go_button.click()
        check(quieta() and hasta(lambda: sale["model"] is not None) and sale["model"].restricted and
              m.bajadas[-1] == "timm/lic", "aceptadas: sí, y sale como restringido")
        # si la ficha llega cuando se está viendo otro, no salta ninguna ventana
        elige("timm/lic2")
        hf.deja = threading.Event()
        w.go_button.click()
        elige("timm/uno")
        hf.deja.set()
        hf.deja = None
        check(hasta(lambda: "waiting for you" in w.elsewhere.text()) and len(vistas) == 2 and
              sale["model"].name == "uno", "con condiciones y viendo otro: espera y lo dice")
        w.elsewhere.linkActivated.emit("go:timm/lic2")
        check(w._live_row()["repo"] == "timm/lic2" and ve()[0] and not visible(w.elsewhere),
              "y el enlace lleva a él")

        # los que no se pueden usar
        elige("timm/pide")
        check(ve() == (False, False, False) and "request access" in w.why_note.text() and
              "https://huggingface.co/timm/pide" in w.why_note.text() and
              "cannot be used" in w.sent_note.text(), "a petición: el motivo y su página")
        elige("timm/malo")
        check(ve() == (False, False, False) and ".safetensors" in w.why_note.text(), "no seguro")
        elige("raro/otro")
        check(ve() == (False, False, True) and "does not know" in w.why_note.text(),
              "todavía no: el motivo, y se puede mirar")
        n = fichas()
        elige("Prior-Labs/tabpfn_3")
        check(ve() == (True, False, False) and w.go_button.text() == "Sign in and download…" and
              sale["model"].key == "tabpfn-3" and "cannot use it until" in w.sent_note.text(),
              "TabPFN: iniciar sesión, como en los revisados")
        w.tabs.setCurrentIndex(0)
        w._picked("tabpfn-3")
        check(ve() == (True, False, False) and w.go_button.text() == "Sign in and download…",
              "que tienen los mismos botones")
        w._picked("dinov2-small")
        caja = w.box
        check(ve() == (True, False, True) and w.go_button.text() == "Download and use", "también")
        m.pausa = 1000
        w.go_button.click()
        w.tabs.setCurrentIndex(LIVE)
        elige("facebook/dinov2-small")
        check(w.box is caja and visible(w.pause_button) and fichas() == n,
              "y la misma descarga en las dos pestañas")
    finally:
        api.anatomy, _shared.LicenceDialog.exec = antes, exec_
    _qt.cierra(w)


def en_segundo_plano():
    """Cambiar de fila a media descarga, pausar, y los fallos."""
    IMG, pesos = "image-classification", [{"rfilename": "model.safetensors"}]
    hf = HuggingFace([ficha("timm/%s" % r, IMG, n, "timm", siblings=pesos,
                            safetensors={"totalFileSize": 5 * 10 ** 6})
                      for n, r in enumerate(("cinco", "cuatro", "tres", "dos", "uno"))])
    m = usa(http=Http(hf))
    w, sale = _qt.abre(OWModelExplorer)
    w.tabs.setCurrentIndex(LIVE)
    w.search_live()
    hasta(lambda: w.task is None)

    def elige(repo):
        w.table.select_keys([repo])
        w._live_chosen()
    m.pausa = 60
    elige("timm/uno")
    w.go_button.click()
    caja = w.box
    hasta(lambda: caja.percent)
    elige("timm/dos")
    check(caja.working and w.box is not caja and "Downloading" in w.elsewhere.text() and
          "uno" in w.elsewhere.text() and visible(w.go_button), "cambiar de fila no la para")
    check(hasta(lambda: "now on this computer" in w.elsewhere.text()) and sale["model"] is None and
          "until it is downloaded" in w.sent_note.text(),
          "al acabar no se envía en lugar del elegido, y lo dice")
    version = next(iter(w.arrived))
    w.elsewhere.linkActivated.emit("go:" + version)
    check(sale["model"].name == "uno" and not w.arrived and not visible(w.elsewhere),
          "el enlace lo elige y entonces se envía")

    # pausa y reanudar, también de lejos y con la ficha a medias
    elige("timm/dos")
    w.go_button.click()
    hasta(lambda: w.box.percent)
    w.pause_button.click()
    check(not w.box.working and w.go_button.text() == "Resume" and visible(w.go_button), "pausa")
    elige("timm/tres")
    elige("timm/dos")
    check(w.go_button.text() == "Resume", "que se recuerda al ver otro")
    w.go_button.click()
    caja = w.box
    hasta(lambda: caja.percent)
    elige("timm/tres")
    w.elsewhere.linkActivated.emit("pause:timm/dos")
    check(not caja.working and caja.paused and not visible(w.elsewhere), "pausa desde lejos")
    elige("timm/dos")
    m.pausa = 0
    w.go_button.click()
    check(hasta(lambda: sale["model"] is not None) and sale["model"].name == "dos", "y reanudar")
    elige("timm/tres")
    hf.deja = threading.Event()
    w.go_button.click()
    w.pause_button.click()
    hf.deja.set()
    hf.deja = None
    _qt.eventos(20)
    check(not w.box.working and w.box.paused and "timm/tres" not in m.bajadas,
          "pausa mientras se pide la ficha")

    # sin red y sin espacio: en el mismo sitio
    hf.fallan["timm/tres"] = api.Unreachable("huggingface.co")
    w.go_button.click()
    check(hasta(lambda: not w.box.working) and "huggingface.co" in w.box.note.text() and
          visible(w.go_button) and not w.Error.active, "sin red, y se puede repetir: %s" %
          w.box.note.text())
    w.go_button.click()
    elige("timm/uno")
    check(hasta(lambda: "tres" in w.elsewhere.text() and "not been downloaded" in
                w.elsewhere.text()), "si falla viendo otro, se dice")
    del hf.fallan["timm/tres"]
    deshaz = espacio(10 ** 6)
    elige("timm/cuatro")
    check("not enough free space" in w.box.note.text() and not visible(w.go_button) and
          visible(w.inside_button), "si no cabe, se sabe antes de pulsar")
    deshaz()
    m.engine.estado = dict.fromkeys(m.engine.parts, api.MISSING)
    elige("timm/cinco")
    elige("timm/cuatro")
    check("200 MB" in w.box.note.text() and "about 5.0 MB" in w.box.note.text(),
          "sin motor: dice lo que cuestan los dos")
    w.go_button.click()
    check(hasta(lambda: sale["model"] is not None) and ("install", "base") in m.engine.llamadas,
          "y con el mismo clic lo instala")
    ajustes = w.settingsHandler.pack_data(w)
    check(not {"described", "boxes"} & set(ajustes), "nada de esto se guarda en el flujo")
    _qt.cierra(w)

    # ya descargado, en otra sesión y sin red
    hf.fallan = {"timm/uno": api.Unreachable("huggingface.co")}
    w, sale = _qt.abre(OWModelExplorer)
    w.tabs.setCurrentIndex(LIVE)
    w.search_live()
    hasta(lambda: w.task is None)
    n = len(hf.pedidas)
    elige("timm/uno")
    check(sale["model"] is not None and sale["model"].name == "uno" and len(hf.pedidas) == n and
          "It is being sent" in w.sent_note.text() and not visible(w.go_button) and
          visible(w.delete_button) and w.anatomy.parts, "ya descargado: se envía sin red")
    w.really_delete(w.current())
    check(sale["model"] is None and visible(w.go_button) and "about" in w.box.note.text(),
          "al borrarlo deja de enviarse y se puede volver a descargar")
    _qt.cierra(w)


def aspecto():
    usa("tabiclv2")
    w, _ = _qt.abre(OWModelExplorer)
    con_datos(w, Table("iris"))
    i18n.set_language("es")
    w.retranslate_dynamic()
    check("modelos" in w.count_label.text(), "español")
    w._picked("tabiclv2")
    w.try_model()
    hasta(lambda: w.task is None)
    w.send_report()
    for ancho in (1340, 700):
        w.show()
        w.resize(ancho, 500)
        _qt.eventos()
        check(not w.grab().isNull(), "se dibuja con %d de ancho" % ancho)
    from AnyQt.QtGui import QPalette, QColor
    p = QPalette(w.palette())
    p.setColor(QPalette.ColorRole.Text, QColor("#eee"))
    w.setPalette(p)
    _qt.eventos(20)
    check(w.names.items and w.names.items[0][2].color.name() == "#eeeeee",
          "al pasar a oscuro, los nombres del mapa cambian de color")
    i18n.set_language("en")
    _qt.cierra(w)


if __name__ == "__main__":
    for parte in (catalogo, datos, descargar, dentro, en_vivo, columnas, para_que,
                  botones, en_segundo_plano, aspecto):
        print("-", parte.__name__)
        parte()
    fin()
