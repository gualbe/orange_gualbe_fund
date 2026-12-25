# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Cómo se enseñan las medidas de una evaluación, igual en Registry y en Evaluation."""
import re
from datetime import datetime

from AnyQt.QtGui import QTextDocument, QTextOption

from .. import known, scores
from ..i18n import get_language, msg_text, say, tr
from ._common import GREEN, GREY, ORANGE, RED, esc, num, percent, seconds, short, size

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
    if not report.fair:
        return tr("Measured with rows it may already know"), ORANGE
    if report.beats and not report.sure:
        return tr("Better here than the best reference, but it may be chance"), ORANGE
    return (tr("Improves on the best reference"), GREEN) if report.beats else \
        (tr("Does not improve on the best reference"), ORANGE)


def report_html(report):
    """Una evaluación guardada, con su referencia al lado."""
    text, color = standing(report)
    known = list(scores.OF_TASK.get(report.task, ()))
    known += [k for k in scores.METRICS if k not in known]
    keys = [k for k in known if k in report.metrics] + \
        [k for k in report.metrics if k not in known]
    keys = keys[:12]
    rows = [[tr("This version")] + [metric_text(k, report.metrics[k]) for k in keys]]
    if report.reference_metrics:
        rows.append([reference_title(report)] + [
            metric_text(k, report.reference_metrics.get(k)) for k in keys])
    about = [day(report.date)]
    n = report.data.get("rows")
    if type(n) is int:
        about.append(say("{} series" if report.task == "forecast" else "{} rows", num(n, 0)))
    if type(report.partitions.get("cuts")) is int:
        about.append(say("{} cuts", report.partitions["cuts"]))
    if report.fingerprint:
        about.append(tr("data {}").format(report.fingerprint[:8]))
    if report.device:
        about.append(report.device)
    return "<b><span style='color:%s'>%s</span></b> <span style='color:%s'>%s</span>%s" % (
        color, esc(text), GREY, esc(" · ".join(a for a in about if a)),
        table([""] + [metric_title(k) for k in keys], rows))


_FIGURE = re.compile(r"[-+−<=p\d][-+−<=p\d., ]*(%|[a-zA-Z]{1,3})?")


def table(head, rows, colors=None):
    """Tabla HTML. ``colors``: ``{(fila, columna): color}``. Las cifras no se parten en dos líneas."""
    whole = lambda v: "<p style='margin:0;white-space:nowrap'>%s</p>" if _FIGURE.fullmatch(
        str(v)) else "%s"
    cell = lambda v, c, i, j: "<td align='%s'>%s</td>" % (
        "left" if j == 0 else "right",
        (whole(v) if j else "%s") % (
            "<span style='color:%s'>%s</span>" % (c, esc(v)) if c else esc(v)))
    out = ["<table cellspacing='0' cellpadding='3'><tr>%s</tr>" % "".join(
        "<td align='%s'><span style='color:%s'>%s</span></td>" % (
            "left" if not j else "right", GREY, esc(h)) for j, h in enumerate(head))]
    for i, r in enumerate(rows):
        out.append("<tr>%s</tr>" % "".join(
            cell(v, (colors or {}).get((i, j)), i, j) for j, v in enumerate(r)))
    return "".join(out) + "</table>"


def show(note, text):
    """Pone ``text`` en una nota que se desplaza. Si alguna tabla no cabe, que se desplace también de
    lado: una cifra cortada se leería como otra."""
    doc = QTextDocument()
    doc.setDefaultFont(note.font())
    wrap = QTextOption()
    wrap.setWrapMode(QTextOption.WrapMode.WordWrap)        # como corta QLabel; si no, mide de menos
    doc.setDefaultTextOption(wrap)
    doc.setHtml(text)
    doc.setTextWidth(10)
    edge = note.contentsMargins()
    note.setMinimumWidth(int(doc.size().width()) + 1 + edge.left() + edge.right())
    note.setText(text)


# -- una evaluación en marcha o acabada -----------------------------------------------------------

def p_text(p):
    return "p < " + num(.001, 3) if p < .001 else "p = " + num(p, 3)


def who(row):
    """Nombre de un candidato: los modelos lo llevan puesto; las referencias se traducen."""
    return row.who.name if row.who.ref is not None else tr(row.who.name)


def conclusion(outcome):
    """``(frase, color)``: si el mejor modelo mejora a la mejor referencia, y con qué seguridad."""
    best, key = outcome.leader, outcome.main
    if best is None and any(not r.fair for r in outcome.rows):
        return tr("Nothing can be concluded: the models may already know these rows."), ORANGE
    if best is None:
        return tr("No model could be evaluated."), ORANGE
    against = outcome.against(best.who.key)
    if against is None:
        return tr("No reference could be calculated: there is nothing to compare it with."), ORANGE
    other, d = outcome.row(outcome.best), against.difference
    figures = "%s %s" % (metric_title(key), tr("{} against {}").format(
        metric_text(key, best.metrics[key]), metric_text(key, other.metrics[key])))
    sure = ""
    if d.sure > 0:
        text, color = tr("{} improves on the best reference, {}: {}"), GREEN
    elif d.sure < 0:
        text, color = tr("{} does worse than the best reference, {}: {}"), RED
    elif d.value > 0:
        text, color = tr("{} does better here than the best reference, {}: {}"), ORANGE
    else:
        text, color = tr("{} does not improve on the best reference, {}: {}"), ORANGE
    if d.p is not None:
        figures += ", " + p_text(d.p)
        if not d.sure:
            sure = tr("The difference may be due to chance.")
    elif d.why == "few":
        sure = tr("There are too few series to know whether the difference is chance."
                  if outcome.task == "forecast" else
                  "There are too few cuts to know whether the difference is chance.")
    return " ".join(v for v in (text.format(best.who.name, who(other), figures) + ".", sure) if v), \
        color


def figures(outcome):
    """La tabla con las medidas de todos. En verde, lo mejor, sin contar a quien ya sabía las filas."""
    good, main = [r for r in outcome.rows if r.metrics], outcome.main
    keys = [main] + [k for k in scores.OF_TASK[outcome.task]
                     if k != main and any(k in r.metrics for r in good)]
    colors = {}
    for j, k in enumerate(keys, 1):
        up = scores.METRICS[k][1]
        have = [r.metrics[k] for r in good if k in r.metrics and r.fair]
        if up is not None and len(have) > 1:
            top = max(have) if up else min(have)
            colors.update({(i, j): GREEN for i, r in enumerate(good)
                           if r.fair and r.metrics.get(k) == top})
    return table([""] + [metric_title(k) for k in keys], [
        [who(r)] + [metric_text(k, r.metrics.get(k)) for k in keys] for r in good], colors)


def outcome_html(outcome):
    """La conclusión, las medidas de todos y, aparte, lo que ha fallado."""
    out = []
    if outcome.done:
        text, color = conclusion(outcome)
        if outcome.done < outcome.total:
            text = tr("So far, with {} of the {} cuts:").format(outcome.done, outcome.total) + \
                " " + text
        head = "<b><span style='color:%s'>%s</span></b>" % (color, esc(text))
        good = [r for r in outcome.rows if r.metrics]
        out.append(head + figures(outcome) + _grey(_reading(outcome, good)))
        said = [known.message(r.who.ref, r.seen, outcome.task == "forecast") for r in good
                if not r.fair]
        out += ["<b><span style='color:%s'>%s</span></b>" % (ORANGE, esc(msg_text(m)))
                for m in said]
    for r in outcome.rows:
        if r.failure is not None:
            out.append("<span style='color:%s'><b>%s</b> %s</span>" % (
                RED, esc(tr("{} has failed and has no figures:").format(who(r))),
                esc(msg_text(r.failure))))
    if outcome.done and outcome.comparisons:
        out.append(_comparisons(outcome))
    return out


def _grey(text):
    return "<span style='color:%s'>%s</span>" % (GREY, esc(text))


def _reading(outcome, good):
    """Cómo se leen las columnas que no se explican solas."""
    n = say("{} series" if outcome.task == "forecast" else "{} rows", num(outcome.size, 0))
    lines = [say("Each figure is the average of the cuts ({} finished, with {}). The best one, in "
                 "green.", outcome.done, n)]
    if any("coverage" in r.metrics for r in good):
        lines.append(tr("The interval should contain {} of the values.").format(
            percent(scores.CONFIDENCE / 100, 0)))
        without = [who(r) for r in good if not r.intervals]
        if without:
            lines.append(tr("Without intervals: {}.").format(", ".join(without)))
    if outcome.task == "forecast":
        lines.append(tr("The quantile loss and the width are in the units of the relative error."))
    return " ".join(lines)


def _comparisons(outcome):
    rows = []
    for c in outcome.comparisons:
        d = c.difference
        rows.append([
            tr("{} against {}").format(who(outcome.row(c.a)), who(outcome.row(c.b))),
            _signed(outcome.main, d.value), "–" if d.low is None else tr("{} to {}").format(
                _signed(outcome.main, d.low), _signed(outcome.main, d.high)),
            "–" if d.p is None else p_text(d.p)])
    text = tr("Each series counts once, with the average of its origins (t test between series)."
              if outcome.task == "forecast" else
              "Test corrected because the cuts share rows (Nadeau and Bengio).")
    if len(rows) > 1:
        text += " " + tr("The p values are corrected for making {} comparisons (Holm); the "
                         "intervals are those of each one on its own.").format(len(rows))
    return "<b>%s</b>%s%s" % (esc(tr("Improvement in {}").format(metric_title(outcome.main))), table(
        ["", tr("Improvement"), tr("95% interval"), tr("Chance")], rows), _grey(text))


def _signed(key, value):
    return ("+" if value > 0 else "−" if value < 0 else "") + metric_text(key, abs(value))


def cost_html(outcome):
    """Tiempo por corte, carga y tamaño. La memoria es de todo el proceso motor."""
    good = [r for r in outcome.rows if r.metrics]
    if not good:
        return ""
    out = "<b>%s</b>%s" % (esc(tr("Cost")), table(
        ["", tr("Learning"), tr("Predicting"), tr("Loading"), tr("Size"), tr("Run on")],
        [[who(r), tr("when predicting") if r.learn is None else seconds(r.learn),
          seconds(r.predict), seconds(r.loading) if r.who.ref is not None else "",
          size(r.size), device_name(r.device)] for r in good]))
    text = tr("Time of one cut (the median). Loading happens only once and is not included.")
    if outcome.memory[0]:
        text += " " + tr("The engine has used up to {} of memory, with everything loaded.").format(
            size(outcome.memory[0]) + (" + %s (GPU)" % size(outcome.memory[1])
                                       if outcome.memory[1] > 1e7 else ""))
    return out + _grey(text)


def device_name(device):
    return {"cpu": tr("Processor"), "": ""}.get(device, tr("Graphics card"))


def repeat_html(found):
    """Lo que ha salido al repetir una evaluación guardada."""
    if found.verdict == "data":
        return "<b><span style='color:%s'>%s</span></b>" % (ORANGE, esc(tr(
            "It cannot be repeated: the connected data is not the data of that evaluation.")))
    if found.verdict == "cuts":
        return "<b><span style='color:%s'>%s</span></b>" % (ORANGE, esc(tr(
            "It cannot be repeated: the data is the same, but it is divided in another way.")))
    same = found.verdict == "same"
    text = tr("Repeated: it gives the same." if same else
              "Repeated: it does not give the same.")
    out = ["<b><span style='color:%s'>%s</span></b>" % (GREEN if same else RED, esc(text))]
    for title, rows in ((tr("This version"), found.rows), (tr("Reference"), found.reference)):
        if rows:
            out.append(table([title] + [metric_title(k) for k, *_ in rows], [
                [tr("Saved")] + [metric_text(k, a) for k, a, _, _ in rows],
                [tr("Now")] + [metric_text(k, b) for k, _, b, _ in rows]],
                {(1, j): GREEN if ok else RED for j, (*_, ok) in enumerate(rows, 1)}))
    note = tr("The same means a difference of less than one part in a thousand, or what two rows "
              "change: the processor and the graphics card do not round alike.")
    if found.changed:
        note += " " + tr("Different now: {}.").format(", ".join(
            "%s %s → %s" % c for c in found.changed))
    return "".join(out) + _grey(note)
