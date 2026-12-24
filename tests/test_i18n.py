# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Todos los mensajes del núcleo están en inglés y en español."""
from _util import check, fin

import re

from _claves_i18n import claves
from orangecontrib.orange_gualbe_fund import i18n
from orangecontrib.orange_gualbe_fund.core.catalog import Catalog

usadas = claves()
check(len(usadas) > 60, "%d textos" % len(usadas))
for k, f in usadas.items():
    es = i18n.ES.get(k)
    huecos = [len(re.findall("{}", x or "")) for x in (k, es)]
    if es is None or huecos[0] != huecos[1]:
        check(False, "%s: %r" % (f, k))
sobran = set(i18n.ES) - set(usadas) - {"Cancelled."}
check(not sobran, "sin traducciones de más %s" % sorted(sobran))
raras = [k for k, v in i18n.ES.items() if k.count("<b>") != v.count("<b>")
         or k.count("</b>") != v.count("</b>") or k.endswith(".") != v.endswith(".")
         or k.endswith("…") != v.endswith("…") or k.endswith(":") != v.endswith(":")]
check(not raras, "mismas marcas y puntuación %s" % raras)
i18n.set_language("es", persist=False)
check(str(i18n.LocalizedError("No connection with {}.", "x")) == "No connection with x."
      and i18n.LocalizedError("No connection with {}.", "x").text() == "No hay conexión con x.",
      "el mismo error en los dos idiomas")
faltan = [(e.key, campo) for e in Catalog() for campo in ("trained_on", "notes")
          if getattr(e, campo) and set(getattr(e, campo)) != {"en", "es"}]
faltan += [e.key for e in Catalog() if e.licence.restricted and set(e.licence.summary) != {"en", "es"}]
check(not faltan, "los textos del catálogo, en los dos idiomas %s" % faltan)
fin()
