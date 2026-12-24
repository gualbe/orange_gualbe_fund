# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Model Explorer: filtros, elección, descarga, radiografía, búsqueda en vivo y prueba con datos."""
import json
import time

import _qt
from _util import check, fin
from _falso import Servidor
from _modelos import usa

from Orange.data import Table

from orangecontrib.orange_gualbe_fund import api, i18n
from orangecontrib.orange_gualbe_fund.core.http import Http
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
    caja = w._box(w.current())
    m.pausa = 100
    caja.go()
    hasta(lambda: caja.working and caja._place is not None)
    w._picked("dinov2-small")
    check(caja.working and w._box(w.current()) is not caja, "mirar otro no para la descarga")
    w._picked("tabiclv2")
    check(w._box(w.current()) is caja, "y al volver se ve su progreso")
    check(hasta(lambda: caja.ready) and visible(w.delete_button) and
          next(c for c in w.cards.cards.cards if c.key == "tabiclv2").here, "acaba y se marca")
    otro, sale2 = _qt.abre(OWModelExplorer)
    otro._picked("tabiclv2")
    w.really_delete(w.current())
    check(not m.store.versions() and not visible(otro.delete_button),
          "borrar: los demás widgets se enteran")
    _qt.cierra(otro)
    m.pausa = 1000
    w._box(w.current()).go()
    hasta(lambda: w._box(w.current()).working)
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
    lista = [{"id": "gente/modelo-libre", "pipeline_tag": "image-classification", "sha": "a" * 40,
              "downloads": 1234, "likes": 1, "lastModified": "2026-01-02T00:00:00.000Z",
              "tags": ["license:mit"], "gated": False, "library_name": "timm"},
             {"id": "gente/sin-licencia", "pipeline_tag": "image-classification", "sha": "b" * 40,
              "downloads": 5, "likes": 1, "lastModified": "2026-01-02T00:00:00.000Z", "tags": [],
              "gated": False}]
    pedidas = []

    class Red(Servidor):
        def request(self, method, url, headers=None, **kw):
            pedidas.append(url)
            if "models?" in url or "search=" in url or kw.get("params"):
                self.contenido[url] = json.dumps(lista).encode()
            return super().request(method, url, headers, **kw)
    m = usa(http=Http(Red({})))
    w, sale = _qt.abre(OWModelExplorer)
    w.tabs.setCurrentIndex(LIVE)
    check(not pedidas and not w.filters.isEnabled() and "are not sent" in w.live_note.text(),
          "abrir la pestaña no usa la red")
    w.live_edit.setText("modelo")
    check(not pedidas, "ni escribir")
    w.search_live()
    check(hasta(lambda: w.task is None) and len(w.table.rows_model.rows) == 2 and pedidas,
          "al pulsar, sí: %s" % _qt.mensajes(w))
    check(not any("heart" in p or m.store.root in p for p in pedidas), "sin datos del usuario")
    w.table.select_keys(["gente/sin-licencia"])
    w._live_chosen()
    check("Unknown licence" in w.details.text() and sale["model"] is None,
          "sin licencia conocida: lo dice")
    lista.clear()
    w.search_live()
    check(hasta(lambda: w.task is None) and "no model that fits" in w.live_note.text(), "ninguno")

    def corta(*_, **__):
        raise api.Unreachable("huggingface.co")
    m.http.session.request = corta
    w.search_live()
    check(hasta(lambda: w.task is None) and _qt.mensajes(w), "sin red: %s" % _qt.mensajes(w))
    w.tabs.setCurrentIndex(0)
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
    for parte in (catalogo, datos, descargar, dentro, en_vivo, aspecto):
        print("-", parte.__name__)
        parte()
    fin()
