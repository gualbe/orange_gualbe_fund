# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Cómo se enseña un entrenamiento: su curva, cómo va y qué ha salido."""
import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import Qt
from AnyQt.QtGui import QColor

from .. import api
from ..core import recipe, training
from ..i18n import msg_text, say, tr
from ._common import BLUE, GREEN, GREY, ORANGE, RED, dots, esc, num, seconds, size
from ._evaluationview import device_name, figures, metric_text, metric_title, p_text, who
from ._shared import TASK_LABELS

MODE_LABELS = {api.LORA: "Small adjustments (LoRA)", api.LAST: "Only the output",
               api.SCRATCH: "From scratch"}
WHY = {training.STEPS: "It has done all its steps.",
       training.PATIENCE: "It has stopped because it was no longer improving.",
       training.UNSTABLE: "It has stopped because it became unstable.",
       training.ASKED: "You have finished it before its last step."}


# cómo se llama en la ficha de una versión lo que guarda su receta, y lo que no dice nada
NAMES = {**recipe.NAMES, "decay": "Weight decay", "rank": "Size of the adjustments",
         "horizon": "Horizon", "columns": "Columns", "classes": "Classes", "series": "Series",
         "validation": "To decide when to stop", "apart": "Set aside", "mode": "How it is trained",
         "design.kind": "Template", "design.task": "Task", "design.values.width": "Width",
         "design.values.heads": "Attention heads", "design.values.layers": "Layers",
         "design.values.columns": "Within each column", "design.values.rows": "Within each row",
         "design.values.context": "Between rows", "design.values.blocks": "Blocks per stage",
         "design.values.size": "Image side", "design.values.patch": "Size of each piece"}
DATA_NAMES = {"rows": "To learn from", "steps": "To learn from"}
SILENT = {"key", "seed", "design.format", "design.mode", "design.rank"}


def name_of(group, key):
    """El nombre de un dato de la receta o de los datos; si no se conoce, el que tenga."""
    found = (DATA_NAMES.get(key) if group == "Data it learnt from" else None) or NAMES.get(key)
    return tr(found) if found else key


def value_of(key, value):
    """Los valores que son una palabra del código, dichos; los demás, ``None``."""
    found = {"mode": MODE_LABELS, "design.task": TASK_LABELS,
             "design.kind": {k: v.name for k, v in api.KINDS.items()}}.get(key, {})
    found = found.get(value) if isinstance(value, str) else None
    return tr(found) if found else None


def draw(p, history, best=None, steps=None, brief=False):
    """La curva: lo que se equivoca al aprender y, en color, con los datos de validación.
    ``brief``: el gráfico es bajo y no cabe el rótulo entero."""
    p.clear()
    rows = [r for r in history if r.get("value") is not None]
    p.setLabel("bottom", tr("Step"))
    p.setLabel("left", tr("Error" if brief else "Error (the lower, the better)"))
    if not rows:
        p.set_heading("")
        return
    loss = [(r["step"], r["loss"]) for r in history if r.get("loss") is not None]
    if loss:
        p.plot(*np.array(loss, dtype=float).T, pen=pg.mkPen(QColor(GREY), width=1.5))
    x, y = (np.array([r[k] for r in rows], dtype=float) for k in ("step", "value"))
    p.plot(x, y, pen=pg.mkPen(QColor(BLUE), width=2.5))
    p.addItem(dots(x, y, BLUE, 6, 220))
    at = np.flatnonzero(x == best) if best is not None else []
    if len(at):
        p.addItem(pg.InfiniteLine(best, pen=pg.mkPen(QColor(GREEN), width=1.5,
                                                     style=Qt.PenStyle.DashLine)))
        p.addItem(dots(x[at], y[at], GREEN, 11, 255))
    values = np.concatenate([y, [v for _, v in loss]])
    # un pico del principio no debe aplastar lo demás
    top = min(values.max(), np.median(values) + 6 * max(np.percentile(values, 90) - np.median(values),
                                                       1e-9)) if len(values) > 8 else values.max()
    low = values.min()
    p.setYRange(low, max(top, y[-1], low + 1e-12), padding=.06)
    p.setXRange(0, max(steps or 0, x.max(), 1), padding=.02)
    mark = lambda c, text: "<span style='color:%s'>■</span> %s" % (c, esc(tr(text)))
    p.set_heading(" &nbsp; ".join(
        ([mark(GREY, "While learning")] if loss else []) + [mark(BLUE, "With the validation data")]
        + ([mark(GREEN, "Best moment")] if len(at) else [])))


def progress_text(d):
    """Por dónde va, con el tiempo que queda según lo medido hasta ahora."""
    out = tr("Step {} of {}").format(num(d["step"], 0), num(d["steps"], 0))
    if d.get("rate"):
        out += " (%s)" % say("{} steps per second", num(d["rate"], 1 if d["rate"] < 100 else 0))
    out += ". "
    if d.get("left") is not None:
        out += tr("About {} left.").format(seconds(d["left"]))
    elif d["step"] < d["steps"]:
        out += tr("The time left will be known after a few steps.")
    return out


def facts(t):
    """En qué se ha ido el entrenamiento: pasos, tiempo, dónde y memoria."""
    out = [tr("Best at step {} of {}.").format(num(t["best"], 0), num(t["step"], 0)),
           tr(WHY[t["why"]]) if t["why"] in WHY else "",
           tr("It took {}.").format(seconds(t["seconds"]))]
    where = device_name(t.get("device") or "")
    if where:
        out.append(tr("Trained on: {}.").format(where + (
            ", " + size(t["gpu_bytes"]) if t.get("gpu_bytes") else "")))
    return " ".join(v for v in out if v)


def result_html(result, scratch):
    """La medida final, sin adornarla: si ha merecido la pena, la tabla y lo que hay que saber."""
    found, key = result.outcome(), result.outcome().main
    mine = found.row(result.trained)
    if mine is None or not mine.metrics:
        why = msg_text(mine.failure) if mine is not None and mine.failure is not None else ""
        return ["<b><span style='color:%s'>%s</span></b> %s" % (
            RED, esc(tr("The new model could not be measured.")), esc(why)), ""]
    out, verdict = [], None
    if result.before is not None and found.row(result.before.version) is not None:
        verdict = _against(result, found, key, result.before.version, result.gain(), scratch)
        out.append(verdict)
    if found.best is not None and found.row(found.best) is not None:
        out.append(_against(result, found, key, found.best, result.gain("reference"), False))
    n = say("{} series" if found.task == "forecast" else "{} rows", num(result.rows, 0))
    text = tr("Measured with what was set aside before training ({}): the model has not seen it."
              ).format(n)
    if any(g is not None and g.low is not None for g in (result.gain(), result.gain("reference"))):
        text += " " + tr("The chance is estimated by comparing the series one by one."
                         if found.task == "forecast" else
                         "The chance is estimated by drawing those rows again 1,000 times.")
    return ["<br>".join(out), figures(found), "<span style='color:%s'>%s</span>" % (GREY, esc(text))]


def _against(result, found, key, other, d, scratch):
    row, mine = found.row(other), found.row(result.trained)
    if d is None:
        return "<span style='color:%s'>%s</span>" % (ORANGE, esc(
            tr("{} could not be measured.").format(who(row))))
    if d.sure > 0:
        text, color = tr("It improves on {}: {}."), GREEN
    elif d.sure < 0:
        text, color = tr("It does worse than {}: {}."), RED
    elif d.value > 0:
        text, color = tr("It does better here than {}, but it may be chance: {}."), ORANGE
    else:
        text, color = tr("It does not improve on {}: {}."), ORANGE
    detail = "%s %s" % (metric_title(key), tr("{} against {}").format(
        metric_text(key, mine.metrics[key]), metric_text(key, row.metrics[key])))
    if d.p is not None:
        detail += ", " + p_text(d.p)
    text = text.format(who(row), detail)
    if scratch and d.value <= 0:
        text += " " + tr("It is what to expect: that one learnt from millions of examples.")
    return "<b><span style='color:%s'>%s</span></b>" % (color, esc(text))
