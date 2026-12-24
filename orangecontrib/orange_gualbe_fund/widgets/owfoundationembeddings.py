# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Foundation Embeddings: de las imágenes a columnas de números, y a un mapa por parecido."""
import os
from dataclasses import dataclass, field

import numpy as np
from AnyQt.QtCore import QSize, Qt
from AnyQt.QtGui import QColor
from AnyQt.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QPushButton,
                             QSizePolicy, QSlider)

from Orange.data import ContinuousVariable, Domain, StringVariable, Table
from Orange.data.util import get_unique_names
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Output

from .. import api, imagemap, images, runtime
from ..core.adapters.base import ModelError
from ..i18n import msg_text, tr
from ._base import FundWidget, progress_of
from ._common import (GREY, ORANGE, Note, NoteArea, esc, num, number, one_of, percent,
                      sanitize_settings, text)
from ._imagemap import ImageMap
from ._model import ModelBox
from ._shared import bus

LEGEND = 8


@dataclass
class Found:
    """Las imágenes que se han podido representar, y las que no."""
    data: Table                          # con las columnas nuevas
    matrix: np.ndarray
    files: list
    skipped: Table = None
    failures: str = ""
    notes: list = field(default_factory=list)


def _folder(value):
    if value is None:
        return None
    if isinstance(value, dict) and set(value) == {"name", "key", "inside"} \
            and all(isinstance(v, str) for v in value.values()):
        return dict(value)
    raise ValueError(value)


def _color(value):
    if value is None or isinstance(value, str):
        return value
    raise ValueError(value)


def _embed(ref, data, folder, column, device, state):
    stop = state.is_interruption_requested
    if data is None:
        data = images.read_folder(folder, stop)
    var = images.find_variable(data, column) or images.find_variable(data)
    if var is None:
        raise ModelError("The data has no column with images.")
    if not len(data):
        raise ModelError("The data has no rows.")
    files = images.paths(data, var)
    with runtime.listening(progress_of(state), stop) as heard:
        matrix, failures = images.embed(ref, files, device)
    wrong = [i for i, _ in failures]
    told = images.explain(files, failures) if failures else ""
    if len(wrong) == len(files):
        raise ModelError("None of the images can be used: {}.", told)
    good = np.setdiff1d(np.arange(len(files)), wrong)
    skipped = None
    if wrong:
        why = StringVariable(get_unique_names(data.domain, "problem"))
        skipped = data[wrong].add_column(why, [msg_text(w) for _, w in failures], to_metas=True)
        skipped.name = data.name
    return Found(_with_columns(data[good], matrix[good], ref), matrix[good],
                 [files[i] for i in good], skipped, told, heard.warnings)


def _with_columns(data, matrix, ref):
    """Los datos con la representación en los atributos. Se llama igual en cualquier tabla: lo
    aprendido con unas imágenes vale para otras."""
    stem = ref.key or ref.name
    names = ["%s %d" % (stem, i + 1) for i in range(matrix.shape[1])]
    new = [ContinuousVariable(n, number_of_decimals=4)
           for n in get_unique_names(data.domain, names, equal_numbers=False)]
    for v in new:
        v.attributes["hidden"] = True            # como Image Analytics: no llenan las listas
    d = data.domain
    out = data.transform(Domain(d.attributes + tuple(new), d.class_vars, d.metas))
    with out.unlocked(out.X):
        out.X[:, len(d.attributes):] = matrix
    out.name = data.name
    return out


def _map(matrix, method, state):
    return imagemap.layout(matrix, method, progress_of(state), state.is_interruption_requested)


class OWFoundationEmbeddings(FundWidget):
    name = "Foundation Embeddings"
    description = "Turn images into columns of numbers and see them on a map, the alike together."
    icon = "icons/foundationembeddings.svg"
    priority = 40
    keywords = ["foundation", "image", "images", "embedding", "dinov2", "siglip", "folder", "map",
                "imagenes", "fotos", "carpeta", "representacion"]

    class Inputs:
        data = Input("Data", Table)
        model = Input("Foundation Model", api.ModelRef)

    class Outputs:
        embeddings = Output("Embeddings", Table, default=True)
        selected = Output("Selected Data", Table)
        skipped = Output("Skipped Images", Table)

    saved_model = Setting(None)                     # referencia, sin rutas ni pesos
    folder = Setting(None, schema_only=True)        # nombre y clave: la ruta no va en el flujo
    image_column = Setting("", schema_only=True)
    color_by = Setting(None, schema_only=True)      # None: la clase; "": sin color
    device = Setting("auto")
    method = Setting(imagemap.PCA)
    thumbnail = Setting(64)

    def __init__(self):
        super().__init__()
        sanitize_settings(self, {
            "folder": _folder, "image_column": text, "color_by": _color,
            "device": one_of(("auto", "cpu", "gpu")), "thumbnail": number(24, 128, int),
            "method": one_of((imagemap.PCA, imagemap.TSNE))})
        self.data = self.given = self.found = self.layout_found = self.was_ready = None
        self.path = self._recall()

        box = self.tbox(self.controlArea, "Images")
        self.folder_button = QPushButton()
        self.folder_button.setAutoDefault(False)
        self.bind(self.folder_button.setText, "Choose a folder…")
        self.folder_button.clicked.connect(self._choose_folder)
        self.origin = Note()
        self.image_combo = QComboBox()
        self.image_combo.activated.connect(self._other_column)
        for w in (self.folder_button, self.origin, self.image_combo):
            box.layout().addWidget(w)

        box = self.tbox(self.controlArea, "Model")
        self.model_box = ModelBox([api.IMAGE], self.saved_model, lambda ref: ref.embeds)
        self.model_box.changed.connect(self._other_model)
        box.layout().addWidget(self.model_box)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        box.layout().addLayout(form)
        self.device_combo = self.tchoice("device", [
            ("auto", "The fastest"), ("gpu", "Graphics card"), ("cpu", "Processor")], self.restart)
        label = QLabel()
        self.bind(label.setText, "Run on:")
        form.addRow(label, self.device_combo)
        row = QHBoxLayout()
        self.stop_button, self.go_button = QPushButton(), QPushButton()
        for b, key, call in ((self.stop_button, "Stop", self.stop),
                             (self.go_button, "Compute", self.restart)):
            b.setAutoDefault(False)
            self.bind(b.setText, key)
            b.clicked.connect(call)
            row.addWidget(b)
        box.layout().addLayout(row)

        box = self.tbox(self.controlArea, "Map")
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        box.layout().addLayout(form)
        self.method_combo = self.tchoice("method", [
            (imagemap.PCA, "Quick (PCA)"), (imagemap.TSNE, "By groups (t-SNE)")], self._other_map)
        self.color_combo = QComboBox()
        self.color_combo.activated.connect(self._other_color)
        self.side_slider = QSlider(Qt.Orientation.Horizontal)
        self.side_slider.setRange(24, 128)
        self.side_slider.setValue(self.thumbnail)
        self.side_slider.valueChanged.connect(self._other_side)
        for key, w in (("Place them:", self.method_combo), ("Color:", self.color_combo),
                       ("Size:", self.side_slider)):
            label = QLabel()
            self.bind(label.setText, key)
            form.addRow(label, w)
        self.whole_button = QPushButton()
        self.whole_button.setAutoDefault(False)
        self.bind(self.whole_button.setText, "See the whole map")
        box.layout().addWidget(self.whole_button)
        gui.rubber(self.controlArea)

        self.legend = Note()
        self.map = ImageMap()
        self.map.set_side(self.thumbnail)
        self.map.selection_changed.connect(self._send_selected)
        self.whole_button.clicked.connect(self.map.reset_view)
        self.note = Note()
        self.mainArea.layout().addWidget(self.legend)
        self.map.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
        self.mainArea.layout().addWidget(self.map, 1)
        self.mainArea.layout().addWidget(NoteArea(self.note))
        bus.changed.connect(self._store_changed)
        self.settingsAboutToBePacked.connect(self._pack_folder)
        self.i18n_init("foundationembeddings")
        self.busy(False)
        self.retranslate_dynamic()
        self.restart()

    def sizeHint(self):
        return QSize(1000, 700)

    # - la carpeta -
    def _workflow_folder(self):
        return self.workflowEnv().get("basedir")

    def _recall(self):
        return images.recall_folder(self.folder, self._workflow_folder()) if self.folder else None

    def _ask_folder(self):
        return QFileDialog.getExistingDirectory(
            self, tr("Folder with images"), self.path or os.path.expanduser("~"))

    def _choose_folder(self):
        folder = self._ask_folder()
        if folder:
            self.use_folder(folder)

    def use_folder(self, folder):
        try:
            self.folder = images.remember_folder(folder, self._workflow_folder())
        except OSError as e:
            self.problem(e)
            return
        self.path = os.path.abspath(folder)
        self.restart()

    def _pack_folder(self):
        """El flujo puede haberse guardado en otro sitio desde que se eligió."""
        if self.folder and self.path:
            self.folder = dict(self.folder,
                               inside=images.inside_of(self.path, self._workflow_folder()))

    # - entradas -
    @Inputs.data
    def set_data(self, data):
        self.data = data

    @Inputs.model
    def set_model(self, ref):
        self.given = ref

    def handleNewSignals(self):
        self.model_box.blockSignals(True)          # se empieza una vez, con todo puesto
        self.model_box.connect_model(self.given)
        self.model_box.blockSignals(False)
        self.restart()

    # - controles -
    def _other_model(self):
        self.saved_model = self.model_box.saved
        self.restart()

    def _other_column(self, i):
        self.image_column = self.image_combo.itemData(i)
        self.restart()

    def _other_color(self, i):
        self.color_by = self.color_combo.itemData(i)
        self.map.set_colors(self._colors())
        self.show_result()

    def _other_side(self, value):
        self.thumbnail = value
        self.map.set_side(value)

    def _other_map(self):
        """Otra forma de colocarlas: la representación no se calcula de nuevo."""
        self._start_map()

    def _store_changed(self):
        if self.model_box.ready != self.was_ready:
            self.restart()

    # - calcular -
    def restart(self):
        self.halt()
        self.clear_notes()
        self.found = self.layout_found = None
        self.was_ready, ref = self.model_box.ready, self.model_box.ref
        self.map.clear()
        for out in (self.Outputs.embeddings, self.Outputs.selected, self.Outputs.skipped):
            out.send(None)
        self._show_origin()
        lost = self.data is None and self.folder is not None and self.path is None
        if ref.data != api.IMAGE or not ref.embeds:
            self.problem(ModelError("{} does not give a representation of the images.", ref.name))
        elif self.data is not None and not images.columns(self.data):
            self.problem(ModelError("The data has no column with images."))
        elif lost:
            self.problem(ModelError("The folder {} is not known on this computer: choose it again.",
                                    self.folder["name"]))
        elif self.was_ready and (self.data is not None or self.path is not None):
            self.launch(_embed, ref, self.data, self.path, self.image_column, self.device)
        self.show_result()

    def _start_map(self):
        if self.found is None:                   # han cambiado los datos entretanto
            return
        self.halt()
        self.layout_found = None
        self.map.clear()
        self.launch(_map, self.found.matrix, self.method)
        self.show_result()

    def stop(self):
        self.halt()
        if self.layout_found is None:            # sin mapa: los números, si los hay, ya han salido
            self.found = None
        self.show_result()

    def busy(self, value):
        self.stop_button.setVisible(value)
        self.go_button.setVisible(not value)
        self.go_button.setEnabled(self.model_box.ready
                                  and (self.data is not None or self.path is not None))

    def completed(self, result):
        if isinstance(result, Found):
            self.found = result
            self.Outputs.embeddings.send(result.data)
            self.Outputs.skipped.send(result.skipped)
            self._later(self._start_map)     # desde aquí no se puede lanzar otra tarea
            self.show_result()
            return
        self.layout_found = result
        self._show_colors()
        self.map.show_images(result.points, self.found.files, self._tips(), self._colors())
        self.show_result()

    def failed(self):
        self.show_result()

    def _send_selected(self):
        chosen = np.flatnonzero(self.map.selected)
        self.Outputs.selected.send(self.found.data[chosen] if len(chosen) else None)
        self.show_result()

    def onDeleteWidget(self):
        bus.changed.disconnect(self._store_changed)
        self.map.shutdown()
        self.model_box.shutdown()
        super().onDeleteWidget()

    # - vistas -
    def retranslate_dynamic(self):
        self.model_box.retranslate()
        self._show_origin()
        self._show_colors()
        self.show_result()

    def _show_origin(self):
        found = images.columns(self.data) if self.data is not None else []
        self.folder_button.setVisible(self.data is None)
        self.image_combo.clear()
        for v in found:
            self.image_combo.addItem(v.name, v.name)
        names = [v.name for v in found]
        if self.image_column in names:
            self.image_combo.setCurrentIndex(names.index(self.image_column))
        self.image_combo.setVisible(len(found) > 1)
        if self.data is not None:
            told = tr("From the data connected: {} rows").format(num(len(self.data), 0))
        elif self.folder is not None:
            told = "<b>%s</b>" % esc(self.folder["name"])
        else:
            told = esc(tr("Each subfolder is a class."))
        self.origin.setText(told)
        self.origin.setToolTip(self.path or "" if self.data is None else "")

    def _color_variable(self):
        if self.found is None:
            return None
        d = self.found.data.domain
        possible = [v for v in d.class_vars + d.metas + d.attributes if v.is_discrete]
        if self.color_by is None:
            return d.class_var if d.class_var is not None and d.class_var.is_discrete else None
        return next((v for v in possible if v.name == self.color_by), None)

    def _show_colors(self):
        chosen = self._color_variable()
        self.color_combo.clear()
        self.color_combo.addItem(tr("(no color)"), "")
        if self.found is not None:
            d = self.found.data.domain
            for v in d.class_vars + d.metas + d.attributes:
                if v.is_discrete:
                    self.color_combo.addItem(gui.attributeIconDict[v], v.name, v.name)
        if chosen is not None:
            self.color_combo.setCurrentIndex(self.color_combo.findData(chosen.name))
        self.color_combo.setEnabled(self.color_combo.count() > 1)

    def _colors(self):
        var = self._color_variable()
        if var is None:
            return None
        palette = [QColor(*(int(x) for x in c)) for c in var.colors]
        return [QColor(GREY) if np.isnan(v) else palette[int(v)]
                for v in self.found.data.get_column(var).astype(float)]

    def _tips(self):
        var = self.found.data.domain.class_var
        names = [esc(os.path.basename(f)) for f in self.found.files]
        if var is None:
            return names
        return ["%s<br>%s: <b>%s</b>" % (n, esc(var.name), esc(var.str_val(v)))
                for n, v in zip(names, self.found.data.get_column(var))]

    def show_result(self):
        found, where = self.found, self.layout_found
        for w in (self.map, self.legend):
            w.setVisible(where is not None)
        self.whole_button.setEnabled(where is not None)
        if where is None:
            told = ""
            if self.task is not None or found is not None:
                told = tr("Computing…")
            elif not self.model_box.ready:
                told = tr("The model is not ready yet: see the panel on the left.")
            elif self.data is None and self.folder is None:
                told = tr("Choose a folder with images, or connect a table that has them.")
            self.note.setText(esc(told))
            return
        var = self._color_variable()
        self.legend.setText(self._legend(var) if var is not None else "")
        self.legend.setVisible(var is not None)
        n = len(found.files)
        chosen = int(self.map.selected.sum())
        lines = [tr("{} images, {} columns.").format(num(n, 0), found.matrix.shape[1])
                 + (" " + tr("Selected: {}.").format(num(chosen, 0)) if chosen else "")]
        same = None if var is None else imagemap.agreement(where, found.data.get_column(var))
        if same is not None:
            lines.append(tr("The most alike image is of the same class in {} of the cases; at "
                            "random, it would be in {}.").format(percent(same[0], 0),
                                                                 percent(same[1], 0)))
        if where.method == imagemap.TSNE:
            how = tr("Alike images are close; the distance between far groups means nothing.")
        else:
            how = tr("The map keeps {} of the differences between the images.").format(
                percent(where.kept, 0))
            if self.method == imagemap.TSNE:
                how = tr("There are too few images for t-SNE: they are placed with PCA.") + " " + how
        lines.append("<span style='color:%s'>%s</span>" % (GREY, esc(
            how + " " + tr("Drag to select, use the wheel to zoom and the right button to move."))))
        lines[:-1] = [esc(t) for t in lines[:-1]]
        if found.skipped is not None:
            lines.append("<span style='color:%s'>%s</span>" % (ORANGE, esc(tr(
                "{} images cannot be used and are left out: {}.").format(
                    num(len(found.skipped), 0), found.failures))))
        lines += ["<span style='color:%s'>%s</span>" % (ORANGE, esc(msg_text(w)))
                  for w in found.notes]
        self.note.setText("<br>".join(lines))

    def _legend(self, var):
        column = self.found.data.get_column(var).astype(float)
        seen, counts = np.unique(column[~np.isnan(column)].astype(int), return_counts=True)
        seen = seen[np.argsort(-counts, kind="stable")]
        out = ["<span style='color:%s'>■</span> %s" % (
            QColor(*(int(x) for x in var.colors[i])).name(), esc(var.values[i]))
            for i in seen[:LEGEND]]
        if len(seen) > LEGEND:
            out.append("<span style='color:%s'>%s</span>" % (
                GREY, esc(tr("and {} more").format(len(seen) - LEGEND))))
        return " &nbsp; ".join(out)

    def send_report(self):
        ref = self.model_box.ref
        self.report_items(((tr("Model"), ref.name), (tr("Licence"), ref.licence)))
        if self.layout_found is not None:
            self.report_plot(self.map)
            self.report_raw(self.legend.text() + "<br>" + self.note.text())


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWFoundationEmbeddings).run()
