# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.

"""Los workflows de Help → Example Workflows, abiertos con los widgets de verdad.

La primera parte vale para cualquier add-on del grupo; ``comprueba_contenido`` contrasta
lo que dicen las notas de estos ejemplos con lo que calculan.
"""
import os
import sys
from xml.etree import ElementTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets"))

import ejemplos_lienzo as lienzo  # noqa: E402  (antes que nada de Orange)
from generar_ejemplos import EJEMPLOS, files  # noqa: E402

from orangecanvas.preview.scanner import preview_parse, scheme_svg_thumbnail  # noqa: E402
from orangecanvas.registry import set_global_registry  # noqa: E402

import numpy as np  # noqa: E402
from orangecontrib.orange_gualbe_fund import api, images, runtime  # noqa: E402
from orangecontrib.orange_gualbe_fund.series import read  # noqa: E402

MAXIMO = 15         # segundos para abrir cada uno, con margen para un ordenador ocupado
fallos = 0


def check(bien, texto):
    global fallos
    print("  ✔" if bien else "  FAIL", texto, flush=True)
    fallos += not bien


def tabla(esquema, titulo):
    """La tabla que envía un nodo."""
    (enviada, *_) = [v for enlace in esquema.links if enlace.source_node.title == titulo
                     for v in esquema.signal_manager.link_contents(enlace).values()]
    return enviada


def nodo(esquema, titulo):
    (n,) = [n for n in esquema.nodes if n.title == titulo]
    return esquema.widget_for_node(n)


# ------------------------------------------------------- común a los add-ons
set_global_registry(lienzo.REGISTRO)
ficheros = sorted(f for f in os.listdir(lienzo.CARPETA) if f.endswith(".ows"))
check(len(ficheros) >= 3, f"hay al menos tres ejemplos ({len(ficheros)})")
check(ficheros == sorted(e["fichero"] for e in EJEMPLOS), "son los del generador")
usados, titulos, abiertos = set(), set(), {}
for ejemplo in EJEMPLOS:
    print(ejemplo["fichero"])
    ruta = os.path.join(lienzo.CARPETA, ejemplo["fichero"])
    arbol = ElementTree.parse(ruta)
    titulo, descripcion, _ = preview_parse(ruta)
    check(titulo == ejemplo["titulo"] and descripcion == ejemplo["descripcion"],
          "título y descripción")
    titulos.add(titulo)
    check(len(arbol.findall(".//annotations/text")) == len(ejemplo["notas"]) > 0, "notas")
    miniatura = scheme_svg_thumbnail(ruta)
    check(miniatura.count("<path") > len(ejemplo["nodos"]), "Orange le genera la miniatura")
    personales = lienzo.rutas_personales(ruta)
    check(not personales, f"sin rutas personales {personales or ''}")

    esquema, errores, segundos = lienzo.abre(ruta)
    check(not errores, f"se carga entero {errores or ''}")
    check((len(esquema.nodes), len(esquema.links))
          == (len(ejemplo["nodos"]), len(ejemplo["enlaces"])), "están los nodos y los enlaces")
    check(all(e.enabled for e in esquema.links), "enlaces activos")
    problemas = lienzo.revisa(esquema, ejemplo.get("avisos", ()), ejemplo.get("vacios", ()))
    check(not problemas, f"salidas con datos y sin errores {problemas or ''}")
    faltan = {n.title: lienzo.ajustes_que_faltan(esquema).get(n.title)
              for n in esquema.nodes if lienzo.es_propio(n)}
    check(not any(faltan.values()), f"fija todos los ajustes del add-on {faltan if any(faltan.values()) else ''}")
    enviados = [id(v) for e in esquema.links
                for v in esquema.signal_manager.link_contents(e).values()]
    lienzo.espera(esquema, calma=1)
    check(enviados == [id(v) for e in esquema.links
                       for v in esquema.signal_manager.link_contents(e).values()],
          "al dar por abierto el flujo ya había acabado todo el cálculo")
    check(segundos < MAXIMO, f"se abre en {segundos:.1f} s")
    usados |= {n.description.qualified_name for n in esquema.nodes if lienzo.es_propio(n)}
    abiertos[ejemplo["fichero"]] = esquema
propios = {w.qualified_name for w in lienzo.REGISTRO.widgets()
           if w.qualified_name.startswith(f"orangecontrib.{lienzo.PAQUETE}.")}
check(usados == propios, f"entre todos usan todos los widgets {propios - usados or ''}")
check(len(titulos) == len(EJEMPLOS), "títulos distintos")


# ---------------------------------------------------------- lo de este add-on
def comprueba_contenido():
    """Sin motor ni modelos, cada widget dice qué falta; y lo que dicen las notas sin ellos.

    Las cifras medidas las contrasta ``assets/ejecutar_ejemplos.py``, con el motor de verdad.
    """
    print("Lo que dicen las notas, sin motor ni modelos")
    uno, _, tres, cuatro, cinco = (abiertos[e["fichero"]] for e in EJEMPLOS)
    catalogo = api.Models(files.default_root()).catalog
    explora = nodo(uno, "Model Explorer")
    check(len(tabla(uno, "Model Explorer")) == len(explora.entries()),
          "1: llega la tabla con todos los modelos")
    check({c.entry.data for c in explora.cards.cards.cards if c.fits[0]} == {"table"},
          "1: los que admiten los datos son los de tablas")

    motor = "{} MB".format(10 * round(runtime.models().engine.plan().download / 1e7))
    for ejemplo, clave in zip(EJEMPLOS, ("tabiclv2", "tabiclv2", "chronos-3-mini", "dinov2-small",
                                         "tabiclv2")):
        modelo, n = catalogo.get(clave), ejemplo["fichero"][0]
        (nota,) = [t for *_, t in ejemplo["notas"] if t.startswith("Needed")]
        check("%s (%d MB)" % (modelo.name, round(modelo.size / 1e6)) in nota and motor in nota
              and not modelo.licence.restricted,
              "%s: la nota dice qué hace falta y cuánto ocupa (%s, %s)" % (n, modelo.name, motor))
        esquema = abiertos[ejemplo["fichero"]]
        for x in esquema.nodes:
            w = esquema.widget_for_node(x)
            caja = getattr(w, "model_box", None)
            if caja is not None and x.title not in ("Foundation Evaluation", "Model Designer"):
                check(caja.ref.key == clave and not caja.ready and not caja.box.isHidden(),
                      "%s: %s pide %s y ofrece conseguirlo" % (n, x.title, caja.ref.name))
    check(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(files.default_root())
              for f in fs) < 100000, "abrirlos no ha descargado nada")

    for titulo, series in (("Forecast CO2", 1), ("Forecast sales", 10)):
        datos = tabla(tres, "CO2 in Mauna Loa" if series == 1 else "Shop sales")
        time, targets, group, covariates = nodo(tres, titulo)._choice()
        leidas = read(datos, targets, time, group, covariates).series
        check(len(leidas) == series, "3: %s ve %d series" % (titulo, len(leidas)))
    ventas = tabla(tres, "Shop sales")
    sin = np.isnan(ventas.get_column("sales"))
    check(sin.sum() == 140 and not np.isnan(ventas.get_column("promotion")).any(),
          "3: faltan dos semanas de ventas de diez tiendas, y se conocen sus promociones")

    dibujos = nodo(cuatro, "Foundation Embeddings")
    imagenes = images.read_folder(dibujos.path)
    check(len(imagenes) == 60 and len(imagenes.domain.class_var.values) == 4,
          "4: encuentra la carpeta de los 60 dibujos, que va junto al flujo")
    diseno = tabla(cinco, "Model Designer")
    check(diseno.mode == api.LORA and diseno.base.key == "tabiclv2", "5: el diseño ajusta TabICLv2")
    check(nodo(cinco, "Model Trainer").apart == 20, "5: aparta una de cada cinco filas")


comprueba_contenido()
print("OK" if not fallos else f"FAIL: {fallos}", flush=True)
lienzo.termina(1 if fallos else 0)
