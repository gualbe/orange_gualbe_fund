# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""La referencia a un modelo: lo que viaja entre widgets y se guarda en flujos y modelos.

Dice qué versión es y de dónde sale, nunca sus pesos. En un equipo que no la tenga, basta para
decir qué falta y, si es del catálogo, para descargarla.
"""
from dataclasses import dataclass

from .adapters import names
from .catalog import EMBEDDING, IMAGE, SERIES, TABLE

FORMAT = 1
# Con qué empieza quien no elige: libres, pequeños y sin cuenta
DEFAULTS = {TABLE: "tabiclv2", SERIES: "chronos-3-mini", IMAGE: "dinov2-small"}


@dataclass(frozen=True)
class ModelRef:
    version: str                  # su identificador en el almacén
    name: str
    data: str                     # table, series o image
    tasks: tuple
    licence: str
    restricted: bool
    forbids: tuple = ()
    key: str = ""                 # en el catálogo; vacío si no está
    page: str = ""

    @classmethod
    def of_entry(cls, entry):
        lic = entry.licence
        return cls(entry.version_id, entry.name, entry.data, tuple(entry.tasks), lic.name,
                   lic.restricted, tuple(entry.forbids), entry.key if entry.reviewed else "",
                   entry.page)

    @classmethod
    def of_manifest(cls, m, catalog):
        """La de una versión guardada; ``None`` si este add-on no sabe usarla."""
        from . import adapters
        if m["adapter"] not in names():
            return None
        entry = catalog.of_origin(m["origin"]) if m["origin"] else None
        known = entry is not None and entry.reviewed and entry.version_id == m["id"]
        name = m["name"] if m["kind"] == "base" else "%s v%d" % (m["name"], m["number"])
        lic = m["licence"]
        return cls(m["id"], name, adapters.get(m["adapter"]).data, tuple(m["tasks"]),
                   lic.get("name") or lic["id"], lic["restricted"], tuple(m["forbids"]),
                   entry.key if known else "", (m["origin"] or {}).get("url") or "")

    @property
    def embeds(self):
        return EMBEDDING in self.tasks

    def to_dict(self):
        return {"format": FORMAT, "version": self.version, "name": self.name, "data": self.data,
                "tasks": list(self.tasks), "licence": self.licence,
                "restricted": self.restricted, "forbids": list(self.forbids), "key": self.key,
                "page": self.page}

    @classmethod
    def from_dict(cls, d):
        """``None`` si no es de este formato: viene de un fichero que no controlamos."""
        try:
            if d["format"] != FORMAT:
                return None
            texts = [d[k] for k in ("version", "name", "data", "licence", "key", "page")]
            lists = [tuple(d["tasks"]), tuple(d["forbids"])]
            if not all(isinstance(v, str) for v in (*texts, *lists[0], *lists[1])) \
                    or type(d["restricted"]) is not bool:
                return None
            return cls(d["version"], d["name"], d["data"], lists[0], d["licence"],
                       d["restricted"], lists[1], d["key"], d["page"])
        except (KeyError, TypeError):
            return None


def available(models, data, task=None):
    """Modelos que se pueden elegir para un tipo de datos: los del catálogo y los guardados."""
    out = {e.version_id: ModelRef.of_entry(e) for e in models.catalog
           if e.data == data and e.adapter and (task is None or task in e.tasks)}
    for m in models.store.versions():
        ref = ModelRef.of_manifest(m, models.catalog)
        if ref is not None and ref.data == data and ref.version not in out \
                and (task is None or task in ref.tasks) and m["state"] != "archived":
            out[ref.version] = ref
    return list(out.values())


def default(models, data):
    return ModelRef.of_entry(models.catalog.get(DEFAULTS[data]))
