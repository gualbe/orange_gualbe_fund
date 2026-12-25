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
# con un solo elemento
VARIOS = re.compile(r"\{\} (?:of the |more |smaller )?(?:rows|series|images|versions|evaluations|cuts|calculations|"
                    r"packages|models|parts|groups|steps|columns|classes|details|origins|comparisons)\b")
# el número es un límite fijo, o nunca puede ser 1
NUNCA_UNO = {k for k in usadas if re.search("up to {}|Up to {}|more than {}", k)} | {
    "about {}, with {} steps",
    "This model only looks at the last {} steps, and there are {}.",
    "Series {} is too short: it needs at least {} steps.",
    "To try a model, at least {} rows with a known target are needed.",
    "Measured with {} rows chosen at random out of {}.", "Tried with {} of {} rows.",
    "There are only {} groups: the data is divided into {} parts.",
    "Each row is predicted by a model that has not seen it ({} parts).",
    "There is only room for {} of the {} origins.", "So far, with {} of the {} cuts:", "{} of {} models",
    "It learns from {} rows, decides when to stop with {} and sets aside {} to measure it.",
    "It learns from {} images, decides when to stop with {} and sets aside {} to measure it.",
    "It learns from {} steps, decides when to stop with the next {} and sets aside the last {} to "
    "measure it.",
    "The p values are corrected for making {} comparisons (Holm); the intervals are those of each one on "
    "its own."}
sin = [k for k in usadas if VARIOS.search(k) and k not in i18n.ONE and k not in NUNCA_UNO]
check(not sin, "todo lo que se cuenta tiene singular %s" % sin)
check(set(i18n.ONE) <= set(usadas) and NUNCA_UNO <= set(usadas), "y ninguno sobra")
datos = lambda k, n: ["d%d" % i if i != i18n.ONE[k][0] else n for i in range(k.count("{}"))]
for idioma, cual in (("en", 1), ("es", 2)):
    i18n.set_language(idioma, persist=False)
    for k, v in i18n.ONE.items():
        m = i18n.LocalizedMessage(k, *datos(k, 1))
        if not m.text() == i18n.say(k, *datos(k, "1")) == v[cual].format(*datos(k, 1)) \
                or str(m) != v[1].format(*datos(k, 1)) or v[cual].endswith(".") != k.endswith("."):
            check(False, "uno, en %s: %r" % (idioma, k))
        for n in (0, 2, 11, "1.000"):
            if i18n.say(k, *datos(k, n)) != i18n.tr(k).format(*datos(k, n)):
                check(False, "%s, en %s: %r" % (n, idioma, k))
i18n.set_language("en", persist=False)
check(i18n.say("{} cuts", 1) == "1 cut" and str(i18n.LocalizedError("{} rows", 1)) == "1 row"
      and i18n.say("Finished.") == "Finished.", "también en los errores, y sin datos no cambia nada")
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
