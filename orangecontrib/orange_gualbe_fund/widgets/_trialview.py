# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""El resultado de probar un modelo con los datos del usuario, junto a sus referencias."""
from .. import trial
from ..i18n import msg_text, say, tr
from ._common import BLUE, GREY, ORANGE, esc, num, percent, seconds, short


def value_text(metric, value):
    if value is None:
        return "–"
    if metric == "accuracy":
        return percent(value, 1)
    return num(value, 3) if metric in ("logloss", "r2", "mase") else short(value, 4)


def as_html(result, wide=150):
    """Tabla con una barra por modelo. La referencia va en gris y no se quita nunca."""
    metrics = [m for m in trial.METRICS if any(m in s.values for s in result.scores)]
    main = result.main if result.main in metrics else metrics[0] if metrics else None
    top = max([s.values[main] for s in result.scores if main in s.values] + [0]) if main else 0
    lines = ["<table cellspacing='0' cellpadding='3'><tr><td></td>%s</tr>" % "".join(
        "<td align='right'>%s</td>" % esc(trial.metric_title(m)) for m in metrics)]
    for s in result.scores:
        color, name = GREY if s.reference else BLUE, esc(trial.title(s))
        cells = "".join("<td align='right'>%s</td>" % value_text(m, s.values.get(m))
                        for m in metrics)
        lines.append("<tr><td>%s</td>%s</tr>" % (name if s.reference else "<b>%s</b>" % name,
                                                 cells))
        if s.failure is not None:
            lines.append("<tr><td colspan='%d'><span style='color:%s'>%s</span></td></tr>" % (
                len(metrics) + 1, ORANGE, esc(msg_text(s.failure))))
        elif main in s.values and top > 0:
            n = max(int(wide * max(s.values[main], 0) / top), 2)
            lines.append("<tr><td colspan='%d'><table cellspacing='0' cellpadding='0'><tr>"
                         "<td width='%d' height='5' bgcolor='%s'></td></tr></table></td></tr>"
                         % (len(metrics) + 1, n, color))
    lines.append("</table>")
    out = ["".join(lines), esc(verdict(result))]
    if result.coverage is not None:
        out.append(esc(tr("The {} interval contains {} of the hidden values.").format(
            percent(result.coverage[0] / 100, 0), percent(result.coverage[1], 0))))
    rows = say("Tried with {} of {} series." if result.task == "forecast" else
               "Tried with {} of {} rows.", num(result.rows, 0), num(result.total, 0))
    spent = result.scores[0].seconds
    out.append("<span style='color:%s'>%s %s%s</span>" % (
        GREY, esc(rows), esc(msg_text(result.how)),
        " " + esc(tr("The model took {}.").format(seconds(spent))) if spent else ""))
    for w in result.warnings:
        out.append("<span style='color:%s'>%s</span>" % (ORANGE, esc(msg_text(w))))
    return "<br>".join(out)


def verdict(result):
    """Si con estos datos compensa, sin adornarlo."""
    if result.seen is not None:
        return tr("Nothing can be concluded with these rows: the model may already know them.")
    better = result.beats_references()
    if better is None:
        return tr("There is nothing to compare it with.")
    metric = trial.metric_title(result.main)
    low = "" if trial.METRICS[result.main][1] else " " + tr("(the lower, the better)")
    return (tr("In {}{}, it improves on the simple references with these data.") if better else
            tr("In {}{}, it does not improve on the simple references with these data.")).format(
                metric[0].lower() + metric[1:] if metric[1:2].islower() else metric, low)
