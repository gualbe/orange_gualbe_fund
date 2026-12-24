# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Cómo se enseñan las medidas de una evaluación, igual en Registry y en Evaluation."""
from datetime import datetime

from .. import scores
from ..i18n import get_language, tr
from ._common import GREEN, GREY, ORANGE, esc, num, percent, short

STATE_LABELS = {"draft": "Draft", "validated": "Validated", "active": "Active",
                "archived": "Archived"}


def metric_title(key):
    return tr(scores.METRICS[key][0]) if key in scores.METRICS else key


def metric_text(key, value):
    if value is None:
        return "–"
    if key in ("accuracy", "smape", "coverage"):
        return percent(value, 1)
    if key in ("rmse", "mae", "width"):
        return short(value, 4)
    return num(value, 3) if abs(value) < 1000 else short(value, 4)


def day(text):
    """Una fecha guardada, en la hora de aquí."""
    try:
        at = datetime.fromisoformat(text).astimezone()
    except (TypeError, ValueError):
        return ""
    return at.strftime("%d/%m/%Y" if get_language() == "es" else "%Y-%m-%d")


def reference_title(report):
    return tr(report.reference) if report.reference else tr("Reference")


def headline(report):
    """Una evaluación en una línea: medida, valor y referencia."""
    key = report.main if report.main in report.metrics else next(iter(report.metrics))
    out = "%s %s" % (metric_title(key), metric_text(key, report.metrics[key]))
    if key in report.reference_metrics:
        out += " (%s)" % " ".join((reference_title(report),
                                   metric_text(key, report.reference_metrics[key])))
    return out


def standing(report):
    """``(texto, color)``: si mejora a la mejor referencia, y si se midió aquí."""
    if report.imported:
        return tr("Imported, not measured here"), GREY
    return (tr("Improves on the best reference"), GREEN) if report.beats else \
        (tr("Does not improve on the best reference"), ORANGE)


def report_html(report):
    """Una evaluación guardada, con su referencia al lado."""
    text, color = standing(report)
    keys = [k for k in scores.METRICS if k in report.metrics] + \
        [k for k in report.metrics if k not in scores.METRICS]
    keys = keys[:12]
    rows = [[tr("This version")] + [metric_text(k, report.metrics[k]) for k in keys]]
    if report.reference_metrics:
        rows.append([reference_title(report)] + [
            metric_text(k, report.reference_metrics.get(k)) for k in keys])
    about = [day(report.date)]
    n = report.data.get("rows")
    if type(n) is int:
        about.append(tr("{} series" if report.task == "forecast" else "{} rows").format(num(n, 0)))
    if type(report.partitions.get("cuts")) is int:
        about.append(tr("{} cuts").format(report.partitions["cuts"]))
    if report.fingerprint:
        about.append(tr("data {}").format(report.fingerprint[:8]))
    if report.device:
        about.append(report.device)
    return "<b><span style='color:%s'>%s</span></b> <span style='color:%s'>%s</span>%s" % (
        color, esc(text), GREY, esc(" · ".join(a for a in about if a)),
        table([""] + [metric_title(k) for k in keys], rows))


def table(head, rows, colors=None):
    """Tabla HTML. ``colors``: ``{(fila, columna): color}``."""
    cell = lambda v, c, i, j: "<td align='%s'>%s</td>" % (
        "left" if j == 0 else "right",
        "<span style='color:%s'>%s</span>" % (c, esc(v)) if c else esc(v))
    out = ["<table cellspacing='0' cellpadding='3'><tr>%s</tr>" % "".join(
        "<td align='%s'><span style='color:%s'>%s</span></td>" % (
            "left" if not j else "right", GREY, esc(h)) for j, h in enumerate(head))]
    for i, r in enumerate(rows):
        out.append("<tr>%s</tr>" % "".join(
            cell(v, (colors or {}).get((i, j)), i, j) for j, v in enumerate(r)))
    return "".join(out) + "</table>"
