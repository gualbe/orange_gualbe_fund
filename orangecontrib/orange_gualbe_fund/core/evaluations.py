# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Las evaluaciones que lleva anotadas una versión: leerlas, y saber si dos se pueden comparar.

Cada una es un diccionario de ``metrics``, en el manifiesto. Lleva medidas, referencia, diferencia,
particiones, semilla, huella de los datos, bibliotecas y dispositivo; nunca datos, nombres de
columnas ni rutas. Las columnas elegidas van por su posición.

Pueden venir de un zip, o de una versión del add-on que aún no existe: aquí no se da nada por
bueno, y lo que no se entiende se queda sin enseñar en vez de romper la ventana.
"""
import math
import re
from dataclasses import dataclass, field

from ..i18n import LocalizedMessage

FORMAT = 1
_HEX = re.compile(r"[0-9a-f]{16,64}\Z")


@dataclass(frozen=True)
class Report:
    """Una evaluación guardada. Lo que falte en una antigua queda vacío."""
    task: str
    metrics: dict                         # medida -> valor
    reference: str                        # nombre en inglés de la mejor referencia, o ""
    reference_metrics: dict
    beats: bool
    imported: bool
    date: str = ""
    id: str = ""
    main: str = ""
    difference: dict = field(default_factory=dict)
    partitions: dict = field(default_factory=dict)
    seed: object = None
    data: dict = field(default_factory=dict)
    libraries: dict = field(default_factory=dict)
    device: str = ""
    cost: dict = field(default_factory=dict)
    seen: str = "no"                      # "yes" o "unknown": el modelo pudo aprender de estas filas

    @property
    def fair(self):
        """Si se ha medido con filas que el modelo no vio al entrenarlo."""
        return self.seen == "no"

    @property
    def fingerprint(self):
        """Huella de los datos, o ""."""
        return _hex(self.data.get("fingerprint"))

    @property
    def cuts(self):
        """Huella de las particiones, o ""."""
        return _hex(self.partitions.get("fingerprint"))

    @property
    def sure(self):
        """Si la mejora no se explica bien por azar. Con pocos cortes no se sabe: tampoco."""
        p, low = self.difference.get("p"), self.difference.get("low")
        known = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
        return self.beats and self.fair and (p < .05 if known(p) else known(low) and low > 0)

    @property
    def repeatable(self):
        """Si lleva todo lo que hace falta para repetirla."""
        return bool(self.fingerprint and self.cuts and self.main in self.metrics)


def _hex(v):
    return v if isinstance(v, str) and _HEX.match(v) else ""


def _numbers(d):
    return {str(k): float(v) for k, v in d.items() if type(v) in (int, float)
            and math.isfinite(v)} if isinstance(d, dict) else {}


def _text(v, most=200):
    return v[:most] if isinstance(v, str) else ""


def _dict(v):
    return v if isinstance(v, dict) else {}


def _verdict(v):
    if v is None:
        return "no"
    v = _dict(v).get("verdict")
    return v if v in ("no", "yes") else "unknown"


def read_one(raw):
    """``Report``, o ``None`` si no se entiende."""
    if not isinstance(raw, dict):
        return None
    metrics = _numbers(raw.get("metrics"))
    if not metrics:
        return None
    ref = _dict(raw.get("reference"))
    named = isinstance(ref.get("metrics"), dict)
    return Report(
        _text(raw.get("task")), metrics, _text(ref.get("name")) if named else "",
        _numbers(ref["metrics"] if named else ref), raw.get("beats_reference") is True,
        raw.get("imported") is not None and raw.get("imported") is not False,
        _text(raw.get("date"), 40), _text(raw.get("id"), 64), _text(raw.get("main"), 40),
        _dict(raw.get("difference")), _dict(raw.get("partitions")), raw.get("seed"),
        _dict(raw.get("data")), _dict(raw.get("libraries")), _text(raw.get("device"), 40),
        _dict(raw.get("cost")), _verdict(raw.get("seen")))


def read(manifest):
    """Las de una versión, de la más antigua a la más reciente."""
    return [r for r in map(read_one, manifest["metrics"]) if r is not None]


def measured(manifest):
    """Si alguna se ha medido en este equipo con filas que el modelo no conocía: las que llegan en
    un zip no lo demuestran, y las hechas con lo que aprendió, tampoco."""
    return any(not r.imported and r.fair for r in read(manifest))


def why_not(manifest):
    """Por qué no se puede dar por buena una versión sin ninguna medida que valga."""
    found = read(manifest)
    if any(not r.imported for r in found):
        return LocalizedMessage(
            "It has only been evaluated with rows it learnt from: evaluate it with others, such as "
            "the Held-out Data of Model Trainer.")
    return LocalizedMessage("Its evaluations come from the imported file: evaluate it on this "
                            "computer first." if found else
                            "Validate this version before activating it.")


def latest(manifest):
    """La que resume una versión: la última medida aquí o, si no hay, la última importada."""
    found = read(manifest)
    here = [r for r in found if not r.imported]
    return (here or found or [None])[-1]


SAME, OTHER_TASK, OTHER_DATA, OTHER_CUTS, UNKNOWN = "same", "task", "data", "cuts", "unknown"


def comparable(a, b):
    """``SAME`` si dos evaluaciones se pueden poner una al lado de otra, o por qué no."""
    if a.task != b.task:
        return OTHER_TASK
    if not (a.fingerprint and b.fingerprint and a.cuts and b.cuts):
        return UNKNOWN
    if a.fingerprint != b.fingerprint:
        return OTHER_DATA
    return SAME if a.cuts == b.cuts else OTHER_CUTS


def pairs(left, right):
    """``(parejas comparables, motivo)`` de las evaluaciones de dos versiones.

    De cada juego de datos y particiones, la última de cada una. Sin ninguna pareja, el motivo más
    cercano a poder compararlas; ``None`` si a alguna le faltan evaluaciones.
    """
    found, reasons = {}, set()
    for a in left:
        for b in right:
            why = comparable(a, b)
            reasons.add(why)
            if why == SAME:
                found[a.task, a.fingerprint, a.cuts] = (a, b)
    order = (OTHER_CUTS, OTHER_DATA, UNKNOWN, OTHER_TASK)
    return list(found.values()), None if found else next((r for r in order if r in reasons), None)
