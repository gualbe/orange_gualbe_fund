# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Model Registry: árbol, comparar, estados, ficheros, espacio, y cambios hechos desde fuera."""
import json
import os
import subprocess
import sys
import time

import _qt
from _util import carpeta, check, fin, lanza
from _modelos import Modelos, base_libre, familia, informe, propia, ref, usa
from test_ajustar import tabla

from AnyQt.QtWidgets import QDialog

from orangecontrib.orange_gualbe_fund import api, fitting, i18n, runtime
from orangecontrib.orange_gualbe_fund.core.cancel import Cancelled
from orangecontrib.orange_gualbe_fund.core.design import Design
from orangecontrib.orange_gualbe_fund.core.files import FileLock
from orangecontrib.orange_gualbe_fund.core.process import python_executable
from orangecontrib.orange_gualbe_fund.widgets import _shared, owmodelregistry as reg
from orangecontrib.orange_gualbe_fund.widgets.owfoundationlearner import OWFoundationLearner
from orangecontrib.orange_gualbe_fund.widgets.owmodelregistry import OWModelRegistry


def filas(w):
    """``[(profundidad, textos)]`` del árbol, de arriba abajo."""
    out = []

    def baja(item, nivel):
        out.append((nivel, [item.text(i).strip() for i in range(7)]))
        for i in range(item.childCount()):
            baja(item.child(i), nivel + 1)
    for i in range(w.tree.topLevelItemCount()):
        baja(w.tree.topLevelItem(i), 0)
    return out


def elige(w, version):
    def busca(item):
        if item.data(0, 256) == version:
            return item
        return next(filter(None, (busca(item.child(i)) for i in range(item.childCount()))), None)
    w.tree.setCurrentItem(next(filter(None, (
        busca(w.tree.topLevelItem(i)) for i in range(w.tree.topLevelItemCount())))))


def botones(w):
    return {k for k, b in w.buttons.items() if not b.isHidden()}


def error(w):
    return str(w.Error.failure) if w.Error.failure.is_shown() else ""


def vacio():
    usa()
    w, sale = _qt.abre(OWModelRegistry)
    w.sent = ()
    w.refresh()
    check(not w.empty.isHidden() and w.tree.isHidden() and "Model Explorer" in w.empty.text()
          and sale["model"] is None and len(sale["versions"]) == 0 and not botones(w),
          "sin modelos dice cómo conseguirlos, y no hay botones que no hagan nada")
    for i in range(3):
        w.tabs.setCurrentIndex(i)
    _qt.eventos()
    w.send_report()
    _qt.cierra(w)


def descargados():
    m = usa("tabiclv2", "chronos-3-mini", "timesfm-3" if any(
        e.key == "timesfm-3" for e in Modelos().catalog) else "dinov2-small")
    w, sale = _qt.abre(OWModelRegistry)
    w.sent = ()
    w.refresh()
    f = filas(w)
    check(len(f) == 3 and all(n == 0 and t[1] == "Active" and t[2] == "Not evaluated yet" and t[3]
                              for n, t in f), "solo descargados: estado, tamaño y sin evaluar")
    check(sale["model"] is not None and "Trained on" in w.details.text()
          and botones(w) == {"archive", "export", "delete"}, "con ficha, y lo que se puede hacer")
    t = sale["versions"]
    check(len(t) == 3 and set(t.get_column("State")) == {2.} and "Identifier" in t.domain,
          "la tabla de versiones")
    v = ref(m, "tabiclv2")
    elige(w, v.version)
    check(sale["model"] == v and w.saved_model == v.to_dict(), "elegir uno lo envía")
    w.archive()
    check(m.store.get(v.version)["state"] == api.ARCHIVED and "restore" in botones(w)
          and "archive" not in botones(w) and sale["model"] == v and "Archived" in [t[1] for _, t in filas(w)],
          "archivar: sigue sirviendo, y se puede sacar")
    w.archived_check.setChecked(False)
    elige(w, ref(m, "chronos-3-mini").version)
    w.refresh()
    check(len(filas(w)) == 2, "sin enseñar las archivadas")
    w.archived_check.setChecked(True)
    elige(w, v.version)
    w.restore()
    check(m.store.get(v.version)["state"] == api.ACTIVE, "sacarlo del archivo")
    # entrada
    otro = ref(m, "chronos-3-mini")
    w.set_model(otro)
    check(w.chosen == otro.version and sale["model"] == otro, "el conectado queda elegido")
    falta = ref(m, "dinov2-base") if any(e.key == "dinov2-base" for e in m.catalog) else \
        api.ModelRef.of_entry(next(e for e in m.catalog if e.version_id not in w.manifests))
    w.set_model(falta)
    check(sale["model"] is None and falta.name in w.summary.text() and not botones(w),
          "conectado uno que no está: se dice y no se envía")
    w.set_model(None)
    elige(w, v.version)
    check(sale["model"] == v and falta.name not in w.summary.text(), "y se puede elegir otro")
    guardado = dict(w.settingsHandler.pack_data(w))
    texto = json.dumps(guardado, default=str)
    check(os.path.expanduser("~") not in texto and m.store.root not in texto,
          "el flujo no guarda rutas")
    w2, s2 = _qt.abre(OWModelRegistry, {"saved_model": v.to_dict()})
    w2.sent = ()
    w2.refresh()
    check(s2["model"] == v, "al abrir el flujo, el mismo")
    w3, s3 = _qt.abre(OWModelRegistry, {"saved_model": falta.to_dict(), "only_different": 7,
                                        "splitter_state": b""})
    w3.sent = ()
    w3.refresh()
    check(s3["model"] is None and falta.name in w3.summary.text(),
          "si ya no está en este ordenador, se dice cuál falta en vez de enviar otro")
    w4, _ = _qt.abre(OWModelRegistry, {"saved_model": {"format": 8}})
    check(w4.current is not None, "un ajuste que no se entiende no lo rompe")
    _qt.cierra(w, w2, w3, w4)


def propias():
    m = usa("tabiclv2", "chronos-3-mini")
    a, b, c = familia(m)
    w, sale = _qt.abre(OWModelRegistry)
    f = filas(w)
    check([(n, t[0]) for n, t in f] == [(0, "Chronos-3 mini"), (0, "TabICLv2"), (1, "Riesgo cardíaco v1"),
                                        (2, "Riesgo cardíaco v2"), (3, "Riesgo cardíaco v3")],
          "el árbol: cada versión, bajo la que sale")
    check([t[1] for _, t in f[2:]] == ["Validated", "Active", "Draft"]
          and "0.840" in f[2][1][2] and "CatBoost" in f[2][1][2], "estado y evaluación con su referencia")
    elige(w, b)
    check(botones(w) == {"back", "archive", "export"} and "is active" in w.why_note.text(),
          "la activa no se puede borrar, y se dice por qué")
    check(sale["model"].name == "Riesgo cardíaco v2", "se envía la versión propia")
    w.go_back()
    check(w.chosen == a and m.store.get(a)["state"] == api.ACTIVE and
          m.store.get(b)["state"] == api.VALIDATED, "volver atrás")
    elige(w, b)
    check("activate" in botones(w), "la que lo era se puede volver a activar")
    w.activate()
    check(m.store.get(b)["state"] == api.ACTIVE, "y se activa")
    elige(w, c)
    check("activate" not in botones(w) and "evaluate it first" in w.why_note.text(),
          "un borrador sin evaluar no se activa, y se dice qué falta")
    html = w.details.text()
    check("optimizer.lr = 0.0005" in html and "Not evaluated yet" in html and "It tunes TabICLv2" in
          html, "la receta y de dónde sale")
    # comparar
    elige(w, b)
    check(w.other_version == ref(m, "tabiclv2").version or w.other_version in (a, c),
          "propone comparar con una de su familia")
    w.other_version = a
    w._show_comparison()
    html = w.compared.text()
    check("same data and the same cuts" in html and "0.910" in html and "0.840" in html
          and "optimizer.lr" in html and "epochs" not in html, "comparar: qué cambia y sus medidas")
    w.different_check.setChecked(False)
    check("epochs" in w.compared.text(), "o todo")
    m.store.add_metrics(a, informe(.99, "d" * 64))
    solo = propia(m, "Otra", 7, ref(m, "tabiclv2").version, evaluada=.7)
    m.store._edit(solo["id"], lambda v: v["metrics"][0]["data"].update(fingerprint="e" * 64))
    w.refresh()
    w.other_version = solo["id"]
    w._show_comparison()
    check("different data" in w.compared.text() and "same cuts" not in w.compared.text(),
          "de otros datos: no se ponen como comparables, y se dice")
    w.other_version = c
    w._show_comparison()
    check("Not evaluated yet: Riesgo cardíaco v3" in w.compared.text(), "sin evaluar")
    # notas
    w.notes.setPlainText("la buena ñ <b>")
    elige(w, a)
    check(m.store.get(b)["notes"] == "la buena ñ <b>" and w.notes.toPlainText() == "",
          "las notas se guardan en su versión aunque se cambie de fila enseguida")
    elige(w, b)
    check(w.notes.toPlainText() == "la buena ñ <b>", "y se vuelven a leer")
    # borrar
    texto = w.delete_text(m.store.get(a))
    check("cannot be undone" in texto and "2 evaluations" in texto and "Riesgo cardíaco v2" in texto
          and "It frees" in texto and "no other copy" in texto,
          "antes de borrar: qué, cuánto libera, qué depende de ella y que no hay otra copia")
    antes = m.store.leftovers()
    w.really_delete(m.store.get(a))
    check(a not in w.manifests and m.store.leftovers() == antes and "freed" in w.state_note.text()
          and " 0 kB" not in w.state_note.text(), "se borra con sus pesos, y dice cuánto ha liberado")
    check(any(t[0] == "Riesgo cardíaco v2" and n == 1 for n, t in filas(w)),
          "la que salía de ella cuelga ahora de la base")
    elige(w, ref(m, "tabiclv2").version)
    check("delete" not in botones(w) and "needs this model" in w.why_note.text(),
          "una base de la que dependen otras no se puede borrar")
    uso = m.store.lease(c)
    elige(w, c)
    check("delete" not in botones(w) and "in use now" in w.why_note.text(), "ni una en uso")
    w.really_delete(m.store.get(c))
    check("in use now" in error(w) and c in w.manifests, "aunque se empiece a usar después de abrir")
    uso.release()
    w.send_report()
    i18n.set_language("es")
    w.retranslate()
    check("Activ" in filas(w)[1][1][1] and "Sin evaluar" in filas(w)[0][1][2], "en español")
    i18n.set_language("en")
    _qt.cierra(w)


def ficheros():
    m = usa()
    a, b, c = familia(m, base_libre(m)["id"])
    w, sale = _qt.abre(OWModelRegistry)
    elige(w, b)
    ruta = os.path.join(carpeta(), "salida ñ.fundmodel")
    w.export_to(ruta)
    check(_qt.espera(w) and os.path.exists(ruta) and "Exported" in w.file_note.text()
          and not w.Warning.note.is_shown(), "exportar")
    otro = usa()
    w.refresh()
    w.import_from(ruta)
    _qt.espera(w)
    v = w.current
    check(v is not None and v["name"] == "Riesgo cardíaco" and len(otro.store.versions()) == 2
          and "imported" in w.file_note.text() and w.Information.note.is_shown()
          and "Imported, not measured here" in w.details.text(),
          "importar en otro sitio: con su base, y sus cifras como importadas")
    check("activate" not in botones(w) and "imported file" in w.why_note.text()
          and v["state"] == api.DRAFT, "que no bastan para activarla")
    w.import_from(ruta)
    _qt.espera(w)
    check("already here" in w.file_note.text() and len(otro.store.versions()) == 2, "otra vez: ya estaba")
    malo = os.path.join(carpeta(), "x.zip")
    with open(malo, "wb") as f:
        f.write(b"no es un zip")
    w.import_from(malo)
    _qt.espera(w)
    check("damaged" in error(w) and w.file_note.text() == "", "un fichero que no vale se dice")
    w.import_from(os.path.join(carpeta(), "no está.zip"))
    _qt.espera(w)
    check(error(w) != "", "o que no está")
    _qt.cierra(w)

    # con condiciones
    m = usa()
    clave = next(e.key for e in m.catalog if e.licence.restricted and "distribution" in e.forbids
                 and e.adapter)
    e = m.ficha(clave)
    base_libre(m, licence=e.licence_record(), forbids=list(e.forbids))
    w, sale = _qt.abre(OWModelRegistry)
    d = reg.ExportDialog(w.current, None)
    check("does not let you share it" in d.note.text() and d.check.isHidden(),
          "exportar uno que lo prohíbe avisa antes, sin impedirlo")
    d.deleteLater()
    ruta = os.path.join(carpeta(), "r.fundmodel")
    w.export_to(ruta)
    _qt.espera(w)
    check(os.path.exists(ruta) and "does not let you share it" in str(w.Warning.note), "y después")
    otro = usa()
    w.refresh()
    vistos, respuesta = [], [QDialog.DialogCode.Rejected]
    exec_, _shared.LicenceDialog.exec = _shared.LicenceDialog.exec, lambda self: (
        vistos.append(self.windowTitle()), respuesta[0])[1]
    w.import_from(ruta)
    _qt.espera(w)
    _qt.eventos()
    check(len(vistos) == 1 and not otro.store.versions() and "have not been accepted" in
          w.file_note.text() and not error(w), "importarlo pide aceptar la licencia: si no, nada")
    respuesta[0] = QDialog.DialogCode.Accepted
    w.import_from(ruta)
    fin_ = time.monotonic() + 20
    while not otro.store.versions() and time.monotonic() < fin_:
        _qt.eventos()
    _qt.espera(w)
    check(len(otro.store.versions()) == 1 and w.current["licence"]["restricted"], "aceptada, entra")
    # unas condiciones que no son del catálogo, con un enlace que no es una página
    raro = reg._Terms({"id": "x", "name": "<b>X</b>", "url": "file:///etc/passwd", "restricted": True,
                       "text_id": None, "subject": "a/<i>b"})
    dialogo = _shared.LicenceDialog(raro)
    texto = dialogo.findChild(reg.Note).text()
    check("file:" not in texto and "<b>X</b>" not in texto and "<i>" not in texto,
          "de un fichero ajeno no se cree el enlace ni el formato")
    dialogo.deleteLater()
    _shared.LicenceDialog.exec = exec_
    _qt.cierra(w)


def parar():
    m = usa("tabiclv2")
    a, *_ = familia(m)
    w, _ = _qt.abre(OWModelRegistry)
    elige(w, a)
    original = m.export_version

    def lento(version, path, base, progress, stop):
        while not stop():
            progress(1, 2)
            time.sleep(.005)
        return original(version, path, base, progress, stop)
    m.export_version = lento
    ruta = os.path.join(carpeta(), "x.fundmodel")
    w.export_to(ruta)
    _qt.eventos()
    check(not w.stop_button.isHidden() and w.import_button.isHidden(), "exportando se puede parar")
    w.stop()
    _qt.espera(w)
    time.sleep(.1)
    check(not os.path.exists(ruta) and not os.path.exists(ruta + ".part") and w.stop_button.isHidden()
          and "nothing has been saved" in w.file_note.text(), "parar no deja un fichero a medias")
    w.export_to(ruta)                             # y cerrar a la vez
    _qt.cierra(w)
    check(not os.path.exists(ruta), "cerrar el widget exportando")


def espacio():
    m = usa("tabiclv2", "chronos-3-mini")
    a, b, c = familia(m)
    # la misma, dos veces: pesos compartidos
    igual = m.store.get(a)
    m.store.add(dict(igual, name="Copia", state=api.DRAFT, parent=None, metrics=[]),
                {n: (f["sha256"], f["size"]) for n, f in igual["files"].items()})
    m.store.delete(c)
    d = m.store.folder("downloads")
    with open(os.path.join(d, "x.part"), "wb") as f:
        f.write(b"x" * 300000)
    os.utime(os.path.join(d, "x.part"), (time.time() - 900,) * 2)
    w, _ = _qt.abre(OWModelRegistry)
    check(w.space is None and w.measure.task is None, "el disco no se mide si no se mira")
    w.tabs.setCurrentIndex(reg.SPACE)
    fin_ = time.monotonic() + 20
    while not w.space_table.rows_model.rows and time.monotonic() < fin_:
        _qt.eventos()
    f = {r["name"]: r for r in w.space_table.rows_model.rows}
    check(f["Riesgo cardíaco v1"]["own"] == 0 and f["Riesgo cardíaco v1"]["shared"] > 0
          and f["Riesgo cardíaco v1"]["shared"] == f["Copia v1"]["shared"]
          and f["Riesgo cardíaco v2"]["own"] > 0 and "Engine for Python 3.11" in f,
          "lo compartido, una sola vez y dicho; y el motor")
    check(not w.weights_check.isHidden() and "0.30 MB" in w.downloads_check.text().replace("0.3 ", "0.30 ")
          and not w.clean_button.isEnabled(), "qué se puede limpiar, y nada marcado de antemano")
    w.downloads_check.setChecked(True)
    check(w.clean_button.isEnabled(), "se elige")
    w.really_clean(False, True)
    check(not os.path.exists(os.path.join(d, "x.part")) and m.store.leftovers()["weights"] > 0
          and "freed" in str(w.Information.note), "se borra solo lo elegido")
    w.really_clean(True, False)
    check(m.store.leftovers()["weights"] == 0 and all(m.store.verify(v) == [] for v in w.manifests),
          "y los pesos que nadie usa, sin tocar los demás")
    malo = os.path.join(m.store.root, "versions", "futuro.json")
    with open(malo, "w", encoding="utf-8") as f:
        json.dump(dict(igual, id="futuro", schema=99), f)
    w.refresh()
    fin_ = time.monotonic() + 20
    while "none are deleted" not in w.space_note.text() and time.monotonic() < fin_:
        _qt.eventos()
        time.sleep(.005)
    check("1 version cannot be read" in w.summary.text() and "newer version" in w.summary.text()
          and "none are deleted" in w.space_note.text(), "una versión que no se entiende se dice")
    _qt.cierra(w)


def entrenamientos():
    m = usa("tabiclv2")
    f = fitting.Fitting.make(Design.tune(ref(m, "tabiclv2"), name="Con curva"), tabla(),
                             fitting.Setup(recipe=(("every", 5), ("steps", 20))))
    hecha = f.run().manifest
    lento = fitting.Fitting.make(Design.tune(ref(m, "tabiclv2"), name="A medias"), tabla(semilla=1),
                                 fitting.Setup(recipe=(("every", 5), ("steps", 20))))
    visto = [0]
    lanza(Cancelled, lambda: lento.run(on_event=lambda e: visto.__setitem__(0, e["step"]),
                                       should_stop=lambda: visto[0] >= 10), "se para a medias")
    w, _ = _qt.abre(OWModelRegistry)
    elige(w, hecha["id"])
    check(not w.curve_frame.isHidden() and len(w.curve.getPlotItem().listDataItems()) >= 2
          and "Best at step 20" in w.details.text(), "la curva de una versión entrenada")
    ficha = w.details.text()
    check("Steps = 20" in ficha and "How it is trained = Small adjustments" in ficha
          and hecha["recipe"]["key"] not in ficha and "design." not in ficha,
          "la receta, dicha con palabras")
    elige(w, ref(m, "tabiclv2").version)
    check(w.curve_frame.isHidden(), "y una descargada no la tiene")
    lanza(api.StoreError, lambda: m.store.delete(ref(m, "tabiclv2").version),
          "la base de un entrenamiento no se borra")
    w.tabs.setCurrentIndex(reg.SPACE)

    def mide(cond):
        limite = time.monotonic() + 20
        while not cond() and time.monotonic() < limite:
            _qt.eventos()
            time.sleep(.005)
        return cond()
    nombres = lambda: {r["name"] for r in w.space_table.rows_model.rows}
    check(mide(lambda: "Training of A medias, paused" in nombres())
          and not w.paused_check.isHidden() and not w.paused_check.isChecked()
          and "Unfinished trainings" in w.space_note.text(), "lo que está a medias cuenta, y se puede limpiar")
    with FileLock(os.path.join(m.store.root, "trainings", lento.key, "lock")).held():
        w.refresh()
        check(mide(lambda: "Training of A medias, running" in nombres()) and w.paused_check.isHidden(),
              "si está en marcha, no")
    w.refresh()
    check(mide(lambda: not w.paused_check.isHidden()), "y al parar, otra vez")
    w.really_clean(False, False, [j for j in w.space[3] if not j.running])
    check(not api.Trainings(m.store.root).all() and mide(lambda: w.paused_check.isHidden())
          and m.store.verify(hecha["id"]) == [], "se borra solo eso")
    _qt.cierra(w)


def antiguas():
    """Las versiones que guardó el add-on antes de saber entrenar no llevan ``training``."""
    m = usa("tabiclv2")
    a, _, c = familia(m)
    carpeta_ = os.path.join(m.store.root, "versions")
    for n in os.listdir(carpeta_):
        with open(os.path.join(carpeta_, n), encoding="utf-8") as f:
            d = json.load(f)
        d.pop("training", None)
        with open(os.path.join(carpeta_, n), "w", encoding="utf-8") as f:
            json.dump(d, f)
    check(all(v["training"] is None for v in m.store.versions()), "se leen igual")
    w, _ = _qt.abre(OWModelRegistry)
    for v in m.store.versions():
        elige(w, v["id"])
        _qt.eventos()
        check(w.current["id"] == v["id"], "y se enseñan: %s" % v["name"])
    from orangecontrib.orange_gualbe_fund.core import trainer
    check(trainer.pace(m, api.TABLE) is None, "y no cuentan para calcular lo que tarda el equipo")
    _qt.cierra(w)


def desde_fuera():
    """Otra Orange cambia el almacén: los widgets abiertos lo ven sin que nadie los avise."""
    m = usa("tabiclv2")
    a, b, c = familia(m)
    w, sale = _qt.abre(OWModelRegistry)
    aprende, s2 = _qt.abre(OWFoundationLearner)
    aprende.set_model(api.ModelRef.of_manifest(m.store.get(c), m.catalog))
    aprende.handleNewSignals()
    check(aprende.model_box.ready, "Foundation Learner usa la versión 3")
    guion = ("import sys; sys.path.insert(0, %r); from orangecontrib.orange_gualbe_fund import api; "
             "s = api.Store(%r); s.annotate(%r, 'desde fuera'); s.delete(%r)" % (
                 os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), m.store.root, a, c))
    subprocess.check_call([python_executable(), "-c", guion])
    fin_ = time.monotonic() + 10
    while (c in w.manifests or aprende.model_box.ready) and time.monotonic() < fin_:
        _qt.eventos()
        time.sleep(.01)
    check(c not in w.manifests and w.manifests[a]["notes"] == "desde fuera"
          and not aprende.model_box.ready, "lo borrado en otra Orange desaparece aquí en los dos widgets")
    cambios = []
    _shared.bus.changed.connect(lambda: cambios.append(1))
    fin_ = time.monotonic() + 2.5
    while time.monotonic() < fin_:
        _qt.eventos()
        time.sleep(.01)
    check(not cambios, "y sin cambios no se avisa a nadie")
    aprende.set_model(api.ModelRef.of_manifest(m.store.get(a), m.catalog))
    aprende.handleNewSignals()
    w.chosen = a
    w.refresh()
    w.really_delete(m.store.get(a))
    check(not aprende.model_box.ready, "lo borrado aquí, al momento")
    _qt.cierra(w, aprende)
    check(_shared.bus._users == 0 and not _shared.bus._timer.isActive(),
          "sin widgets abiertos no se mira el disco")


if __name__ == "__main__":
    for prueba in (vacio, descargados, propias, ficheros, parar, espacio, entrenamientos, antiguas,
                   desde_fuera):
        if len(sys.argv) == 1 or prueba.__name__ in sys.argv[1:]:
            prueba()
    runtime.use(None)
    fin()
    sys.exit()
