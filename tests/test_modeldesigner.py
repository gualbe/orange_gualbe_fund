# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Model Designer: dibujar, estimar, avisar y mandar un diseño que Model Trainer sabe usar.

``test_modeldesigner.py [parte…]`` lanza solo esas partes.
"""
import os
import sys
import warnings

import _qt
from _util import check, fin
from _modelos import fotos, ref, usa
from test_ajustar import tabla
from test_evaluar import ondas
from test_modeltrainer import SIGLAS

from Orange.data import Domain

from orangecontrib.orange_gualbe_fund import api, fitting, i18n, images
from orangecontrib.orange_gualbe_fund.core import recipe as recipes, trainer
from orangecontrib.orange_gualbe_fund.core.design import Design
from orangecontrib.orange_gualbe_fund.widgets import _common, owmodeldesigner as md
from orangecontrib.orange_gualbe_fund.widgets._i18n_qt import switch_language
from orangecontrib.orange_gualbe_fund.widgets.owmodeldesigner import OWModelDesigner
from orangecontrib.orange_gualbe_fund.widgets.owmodeltrainer import OWModelTrainer

warnings.simplefilter("ignore")


def abre(datos=None, modelo=None, ajustes=None):
    w, sale = _qt.abre(OWModelDesigner, ajustes)
    pon(w, datos, modelo)
    w.sent = None
    w.refresh()                                     # lo que se manda al abrir, ahora que se escucha
    return w, sale


def pon(w, datos=None, modelo=None):
    w.set_data(datos)
    w.set_model(modelo)
    w.handleNewSignals()


def dibujar():
    m = usa(motor=False)                            # ni motor ni modelos: también se diseña
    w, sale = abre()
    d = sale["design"]
    check(d == Design.new("table", name=d.name) and d.size == "mini", "sin nada, uno de tablas mini")
    check(len(w.diagram.cards) == len(d.blocks()) == 5, "un recuadro por bloque")
    antes = w.diagram.cards[1]
    combo = antes.fields["columns"][1]
    combo.setCurrentIndex(combo.findData(4))
    combo.activated.emit(combo.currentIndex())
    d = sale["design"]
    check(d.values["columns"] == 4 and d.size == "" and "× 4" in antes.title.text(),
          "se cambia un número en su bloque, y se dibuja")
    check(w.diagram.cards[1] is antes, "sin rehacer los recuadros: no se pierde el foco")
    check(not any(b.isChecked() for b in w.size_buttons.values())
          and not w.custom_note.isHidden(), "ya no es de ningún tamaño")
    check(_common.num(d.parameters, 0) in w.numbers_note.text(), "los parámetros son los suyos")
    w._set_size("medium")
    check(sale["design"].size == "medium" and w.size_buttons["medium"].isChecked(), "un tamaño")
    for kind in api.KINDS:
        w._pick(kind)
        d = sale["design"]
        check(d.kind == kind and not d.problems() and Design.from_dict(d.to_dict()) == d, kind)
        for s in api.SIZES:
            w._set_size(s)
            r, total, memory, spent, mine = w.estimate(sale["design"])
            check(total == sale["design"].parameters and memory > 0 and spent > 2 and not mine,
                  "%s %s: %d MB, %d s" % (kind, s, memory / 1e6, spent))
    w._pick("table")
    check(sale["design"].size == "medium", "al volver a una plantilla, lo que se había cambiado")
    w.name_edit.setText("  Cargos  ")
    w.name_edit.editingFinished.emit()
    check(sale["design"].name == "Cargos", "con su nombre")
    # lo guardado en el flujo
    x, vuelve = abre(ajustes=w.settingsHandler.pack_data(w))
    check(vuelve["design"] == sale["design"], "al abrir el flujo, el mismo diseño")
    malo = {"what": "otra", "rank": 7, "saved": {"table": {"kind": "table", "values": {"width": 1e9}},
                                                 "series": 3}, "tune_mode": 1}
    y, bien = abre(ajustes=malo)
    check(bien["design"].size == "mini" and y.rank == 8, "unos ajustes estropeados no lo impiden")
    _qt.cierra(w, x, y)
    m.close()


def avisar():
    m = usa()
    w, sale = abre()
    w._pick("series")
    w._changed("width", 128)
    w._changed("heads", 3)
    check(sale["design"] is None and "128" in w.trouble_note.text()
          and not w.trouble_note.isHidden(), "lo que no cuadra se dice y no se manda")
    w._changed("heads", 4)
    check(sale["design"] is not None and w.trouble_note.isHidden(), "y al arreglarlo, sí")
    w._pick("transformer")
    w._changed("size", 64)
    w._changed("patch", 12)
    check(sale["design"] is None and "12" in w.trouble_note.text(), "trozos que no encajan")
    # con datos
    w._pick("table")
    casas, pocas = tabla(80, clases=0), tabla(80)
    w._set_task(api.CLASSIFICATION)
    pon(w, casas)
    check(w.trouble and sale["design"].task == api.CLASSIFICATION, "otra tarea: se avisa")
    w._set_task(api.REGRESSION)
    check(not w.trouble and sale["design"].task == api.REGRESSION, "y se arregla ahí mismo")
    pon(w, pocas)
    check(bool(w.trouble), "con los datos cambiados, otra vez")
    w._pick("convolution")
    check("image" in w.trouble_note.text(), "imágenes sin imágenes")
    w._pick("series")
    check(not w.trouble, "una tabla con números sirve de series")
    pon(w, pocas.transform(Domain(pocas.domain.attributes)))
    w._pick("table")
    check("target" in w.trouble_note.text(), "sin objetivo")
    # cuánto cabe en el equipo
    total, md.machine.total_memory = md.machine.total_memory, lambda: 4e9
    try:
        w._set_size("medium")
        check(md.ORANGE in w.numbers_note.text(), "si no cabe, se dice")
        d = sale["design"]
        poca = fitting.usual(d, md.EXAMPLE)
        check(poca["batch"] < recipes.default(d, md.EXAMPLE)["batch"], "y se empieza con menos")
        md.machine.total_memory = lambda: 128e9
        check(fitting.usual(d, md.EXAMPLE) == recipes.default(d, md.EXAMPLE), "si cabe, lo de siempre")
    finally:
        md.machine.total_memory = total
    _qt.cierra(w)
    m.close()


def ajustar():
    m = usa("tabiclv2")
    w, sale = abre(tabla(80), ref(m, "tabiclv2"))
    d = sale["design"]
    check(d.base.key == "tabiclv2" and d.mode == api.LORA and w.kind == md.TUNE
          and not w.kind_combo.isEnabled(), "un modelo conectado es para ajustarlo")
    combo = w.diagram.cards[1].fields["rank"][1]
    combo.setCurrentIndex(combo.findData(16))
    combo.activated.emit(combo.currentIndex())
    check(sale["design"].rank == 16, "se elige el tamaño de los ajustes en su bloque")
    w.tune_mode = api.LAST
    w.refresh()
    check(sale["design"].mode == api.LAST and len(w.diagram.cards) == 2, "o solo la salida")
    pon(w, tabla(80), ref(m, "chronos-3-mini"))
    check(sale["design"] is None and "Chronos-2" in w.trouble_note.text(),
          "los que no se pueden ajustar se dicen, con el motivo")
    pon(w, None, ref(m, "chronos-2-small"))
    check(sale["design"].base.key == "chronos-2-small", "y sin descargarlo también se diseña")
    check(trainer.parameters(m, sale["design"]) > 10 ** 6, "con los parámetros del catálogo")
    pon(w, tabla(80, clases=0))
    check(w.kind != md.TUNE and sale["design"].task == api.REGRESSION,
          "sin modelo ni nada elegido, según los datos")
    pon(w, ondas(160, 2, True))
    check(sale["design"].kind == "series", "series")
    pon(w, images.read_folder(fotos()))
    check(sale["design"].kind == "convolution", "imágenes")
    _qt.cierra(w)
    m.close()


def entrenar():
    """El diseño llega a Model Trainer, y el tiempo se corrige con lo que tarda este equipo."""
    m = usa("tabiclv2")
    datos = tabla(80)
    w, sale = abre(datos)
    w.name_edit.setText("De casa")
    w.name_edit.editingFinished.emit()
    check(trainer.pace(m, api.TABLE) is None, "aún no se sabe lo que tarda este equipo")
    t, fuera = _qt.abre(OWModelTrainer, {"own_numbers": True, "numbers": {
        "table/scratch": {"steps": 40, "every": 5}}})
    t.set_data(datos)
    t.set_design(sale["design"])
    t.handleNewSignals()
    check(_qt.espera(t, 60) and t.design() == sale["design"], "llega entero")
    t.train()
    check(_qt.espera(t, 100) and fuera["model"] is not None
          and fuera["model"].name.startswith("De casa"), "se entrena, con su nombre")
    guardado = m.store.versions(kind="own")[0]
    check(guardado["recipe"]["design"]["values"] == sale["design"].values, "con sus números")
    check(trainer.pace(m, api.TABLE) is not None and w.estimate(sale["design"])[4],
          "y ya se calcula con lo que ha tardado")
    _qt.cierra(w, t)
    m.close()


def idiomas():
    m = usa("tabiclv2")
    w, _ = abre(tabla(80, clases=0))
    try:
        switch_language("es")
        for kind in list(api.KINDS) + [md.TUNE]:
            w._pick(kind)
            _qt.eventos()
            w.send_report()
        faltan = set(i18n.missing_keys()) - SIGLAS
        check(not faltan, "no falta ningún texto %s" % sorted(faltan))
        check(w.diagram.cards[0].title.text() == "<b>El modelo descargado</b>", "en español")
    finally:
        switch_language("en")
    check(w.kind_combo.currentText() == "Adjust a downloaded model", "y vuelve al inglés")
    w.resize(700, 480)
    w.show()
    _qt.eventos(20)
    try:
        for idioma, kind in (("en", "transformer"), ("es", "transformer"), ("es", "table"),
                             ("es", "convolution"), ("es", "series")):
            switch_language(idioma)
            w._pick(kind)
            _qt.eventos(20)
            ancho = w.diagram.parentWidget().width()
            check(all(c.x() + c.width() <= ancho for c in w.diagram.cards)
                  and w.diagram.minimumSizeHint().width() <= ancho
                  and all(q.geometry().right() < q.parentWidget().width()
                          and q.geometry().bottom() < q.parentWidget().height()
                          for c in w.diagram.cards for _, k, _ in c.fields.values()
                          for q in (k.parentWidget(),)),
                  "en pequeño no se corta a lo ancho: %s, %s, %d de %d" % (
                      idioma, kind, w.diagram.minimumSizeHint().width(), ancho))
    finally:
        switch_language("en")
    _qt.cierra(w)
    m.close()


PARTES = {"dibujar": dibujar, "avisar": avisar, "ajustar": ajustar, "entrenar": entrenar,
          "idiomas": idiomas}

if __name__ == "__main__":
    for parte in sys.argv[1:] or PARTES:
        PARTES[parte]()
    fin()
