# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Manual de usuario de orange_gualbe_fund, en PDF. Lo hace LibreOffice a partir de un Word, que se
queda en el equipo donde se genera: con él se compara la versión web.

    generar_manual.py CARPETA_DE_CAPTURAS CARPETA_DE_SALIDA

Las capturas salen de ejercicios.py y flujos.py; generar.sh lo encadena todo, con la versión web.
Se genera dos veces: la segunda, con los números de página del índice, que se buscan en el PDF de
la primera. Necesita python-docx, pypdf y Pillow.
"""
import json
import os
import subprocess
import sys
import tempfile
import tomllib

import ejercicios_texto
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt
from maquetacion import ACENTO_HEX, GRIS, SUAVE, Manual

NOMBRE = "Manual_usuario_orange_gualbe_fund"
AQUI = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(AQUI, "..", "..", "pyproject.toml"), "rb") as _f:
    VERSION = tomllib.load(_f)["project"]["version"]
SOFFICE = "/Applications/LibreOffice.app/Contents/MacOS/soffice"
WIDGETS = (
    ("modelexplorer", "Model Explorer", "**Enseña** los modelos que hay, para qué sirven, cuánto "
     "ocupan y con qué condiciones. Los descarga y los prueba con tus datos."),
    ("foundationlearner", "Foundation Learner", "**Clasifica o predice valores** con una tabla o con "
     "imágenes. Funciona en Test and Score y en Predictions."),
    ("foundationforecaster", "Foundation Forecaster", "**Pronostica** una o muchas series temporales "
     "y dibuja lo seguro que está."),
    ("foundationembeddings", "Foundation Embeddings", "**Convierte imágenes en números** y coloca "
     "las parecidas cerca en un mapa."),
    ("modeldesigner", "Model Designer", "**Dibuja** un modelo propio por bloques, o decide cómo se "
     "ajusta uno descargado."),
    ("modeltrainer", "Model Trainer", "**Entrena** ese modelo con tus datos, con pausa y "
     "reanudación, y dice si ha merecido la pena."),
    ("modelregistry", "Model Registry", "**Guarda las versiones**: compararlas, volver atrás, "
     "exportarlas, importarlas y liberar espacio."),
    ("foundationevaluation", "Foundation Evaluation", "**Mide** uno o varios modelos junto a "
     "referencias sencillas y dice con qué seguridad."))


def portada(m):
    for _ in range(3):
        m.doc.add_paragraph()
    p = m.doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for i, (icono, nombre, _) in enumerate(WIDGETS):
        if i:
            p.add_run("  ")
        m.dibujo(p, m._png("icono_" + icono), 1.25, "Icono de " + nombre)
    m.doc.add_paragraph()
    p = m.doc.add_paragraph(style="Title")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Foundation Models para Orange")
    m.p("Manual de usuario del add-on **orange_gualbe_fund**", True, 15, GRIS, 4)
    m.p("Guía práctica y visual, con ejercicios paso a paso", True, 12.5, GRIS, 30)
    t = m._tabla(1, [13], (160, 240))
    c = t.rows[0].cells[0]
    m._celda(c, SUAVE, SUAVE, ACENTO_HEX)
    m.rico(c.paragraphs[0], "**Qué encontrarás en este manual**")
    for tx in ("Qué es un modelo fundacional, y cuándo compensa frente a uno clásico.",
               "Los ocho widgets, con sus controles señalados y explicados.",
               "Qué modelo elegir, qué permite su licencia y qué significa cada etiqueta.",
               "Cinco workflows de ejemplo que ya vienen montados en Orange.",
               "Diez ejercicios guiados, con las pantallas y las cifras que se obtienen.",
               "Qué hacer ante cada aviso, el uso desde Python y un glosario."):
        m.rico(c.add_paragraph(style="List Bullet"), tx).paragraph_format.space_after = Pt(2)
    m._cierra(t, [13])
    for _ in range(5):
        m.doc.add_paragraph()
    m.p("Versión %s del add-on · Diciembre de 2026" % VERSION, True, 10.5, GRIS, 2)
    m.p("Gualberto Asencio Cortés", True, 10.5, GRIS, 2)
    m.p("Licencia GPL-3.0-or-later", True, 9, GRIS)


def introduccion(m):
    m.h1("1. Qué son y cuándo compensan")
    m.p("Un modelo clásico empieza sin saber nada y aprende solo de tus datos. Un **modelo "
        "fundacional** ya viene entrenado: alguien le ha enseñado antes millones de ejemplos, y tú "
        "aprovechas lo que sabe. **orange_gualbe_fund** trae esos modelos a Orange, para tablas, "
        "series temporales e imágenes, sin escribir código y sin que tus datos salgan del ordenador.")
    m.h2("1.1. La idea en una imagen")
    m.figura("idea", "El trabajo largo ya está hecho. Tú pones tus datos.", borde=False)
    m.tabla(["Con…", "El modelo ha visto antes…", "Y con los tuyos hace esto"], [
        ["Tablas", "Muchísimas tablas inventadas, con sus respuestas", "Lee tus filas conocidas y "
         "contesta por las demás. No se entrena"],
        ["Series", "Miles de series: ventas, energía, clima…", "Lee el pasado de la tuya y la "
         "continúa, con un intervalo"],
        ["Imágenes", "Millones de fotos", "Convierte cada imagen en números; con ellos aprende un "
         "clasificador sencillo"]], [2.4, 6.4, 7.8])
    m.h2("1.2. Cuándo compensan")
    m.tabla(["Suelen compensar si…", "Quizá no hagan falta si…"], [
        ["Tienes pocos datos o pocas etiquetas, sobre todo con imágenes", "Un modelo sencillo ya "
         "acierta lo que necesitas"],
        ["Quieres un buen resultado sin ajustar parámetros", "Tienes que explicar cada decisión: "
         "una regresión o un árbol se leen mejor"],
        ["Hay muchas series parecidas que pronosticar", "Necesitas miles de respuestas por segundo o un "
         "equipo muy modesto"],
        ["Quieres una referencia exigente para tu propio método", "La tabla es enorme: con cientos de miles de "
         "filas, un método como CatBoost suele ser más cómodo"]], [8.3, 8.3])
    m.p("No te fíes de la fama: mídelo. Esto es lo que ha salido en los ejercicios de este manual, "
        "siempre junto a la mejor referencia sencilla:", junto=True)
    m.tabla(["Datos", "Medida", "Modelo", "Referencia", "¿Mejora?"], [
        ["Pacientes del corazón (303)", "AUC ↑", "0,911", "0,910", "No se distingue"],
        ["Precio de casas (506)", "RMSE ↓", "2,72", "3,09", "Puede ser azar (p = 0,31)"],
        ["Ventas de 10 tiendas", "MASE ↓", "0,65", "0,85", "**Sí** (p = 0,011)"],
        ["CO₂ del aire, 24 meses", "MAE ↓", "0,20", "1,88", "Mucho, pero es una sola serie"],
        ["60 dibujos, 12 etiquetas", "Aciertos ↑", "46 de 48", "–", "Sin comparar"]],
        [5.0, 2.4, 2.2, 2.4, 4.6], 9)
    m.recuadro("atencion", "Son cinco casos pequeños, elegidos para aprender. No demuestran que un "
               "modelo sea mejor en general. Con tus datos puede ir mejor o peor, y por eso el add-on "
               "pone una referencia al lado de cada cifra.")
    m.h2("1.3. Tres maneras de usarlos")
    m.tabla(["Manera", "Qué haces", "Cuándo", "Ejercicios"], [
        ["**Tal cual**", "Descargar y predecir", "Siempre lo primero", "1 a 6"],
        ["**Ajustado**", "Enseñarle un poco más, con tus datos", "Si tal cual se queda corto y "
         "tienes unos cientos de filas o más", "7 y 9"],
        ["**Propio**", "Diseñar una red y entrenarla desde cero", "Para aprender, investigar o con "
         "datos muy distintos de los habituales", "8"]], [2.4, 5.2, 6.8, 2.2])
    m.h2("1.4. Qué no hace")
    m.lista("**No promete que ajustar mejore.** Si la diferencia puede ser casualidad, lo dice.",
            "**No envía tus datos a ninguna parte.** La red solo se usa cuando pulsas un botón que lo "
            "dice: instalar el motor, descargar un modelo, buscar o mirar por dentro uno sin "
            "descargar.",
            "**No ejecuta código** que venga con un modelo, ni guarda tus cuentas o contraseñas.",
            "**No trabaja con texto.** No es un asistente ni un traductor.")
    m.h2("1.5. Por dónde empezar")
    m.tabla(["Si quieres…", "Ve a…", "Necesitarás"], [
        ["Probarlo cuanto antes", "Apartado 2.1 y ejercicio 1", "Unos 20 minutos"],
        ["Ver un workflow ya montado", "Apartado 2.6", "El add-on instalado"],
        ["Usarlo en tu trabajo con tablas", "Ejercicios 1 a 3", "Una hora"],
        ["Pronosticar series", "Ejercicios 4 y 5", "Media hora"],
        ["Trabajar con imágenes", "Ejercicio 6", "10 minutos"],
        ["Ajustar o crear tus modelos", "Ejercicios 7 a 10", "Haber hecho el 3"],
        ["Elegir modelo o entender una licencia", "Capítulo 4", "–"],
        ["Entender una cifra", "Capítulo 6 y glosario", "–"],
        ["Resolver un aviso o un problema", "Capítulo 7", "–"]], [6.6, 5.2, 4.8])


def primeros_pasos(m):
    m.h1("2. Instalación y primeros pasos")
    m.h2("2.1. Instalar el add-on")
    m.p("Necesitas **Orange 3.32 o posterior** y, para trabajar con comodidad, 8 GB de memoria y unos "
        "2 GB libres en el disco.")
    m.pasos("En Orange, abre el menú **Options → Add-ons…**",
            "Pulsa **Add more…**, escribe `orange_gualbe_fund` y acepta.",
            "Marca su casilla en la lista, pulsa **OK** y espera a que termine.",
            "Reinicia Orange. En el panel de widgets aparece la categoría **Foundation Models**, de "
            "color frambuesa.")
    m.recuadro("consejo", "Si prefieres el terminal, usa el Python de Orange, no el del sistema. En "
               "macOS: `/Applications/Orange.app/Contents/MacOS/python -m pip install "
               "orange_gualbe_fund`. Para actualizar, añade `--upgrade`. Actualizar no borra tus "
               "modelos ni tus versiones.")
    m.h2("2.2. Instalar el motor")
    m.p("Los modelos necesitan bibliotecas que Orange no trae, como PyTorch. Al conjunto lo llamamos "
        "**el motor**. Se instala aparte, en su propia carpeta y con un botón: tu Orange no cambia.")
    m.pasos("Añade cualquier widget que use modelos, por ejemplo **Foundation Learner**.",
            "Lee el recuadro: dice qué falta, cuánto descarga, cuánto ocupa y el espacio libre.",
            "Pulsa «Instalar y descargar» y espera. Puedes pulsar «Pausa» y seguir después: lo "
            "descargado no se pierde.")
    m.figura("cap2_learner", "Antes de empezar: el recuadro dice qué falta y un botón lo consigue.",
             13.5, marcas=("model_box", "boton:Instalar y descargar"))
    m.tabla(["", "Se descarga", "Ocupa"], [
        ["Motor", "227 MB", "887 MB; cerca de 1 GB cuando ya se ha usado"],
        ["TabICLv2 (tablas)", "225 MB", "225 MB"], ["Chronos-3 mini (series)", "93 MB", "93 MB"],
        ["DINOv2 small (imágenes)", "88 MB", "88 MB"]], [6, 4, 6.6])
    m.p("El motor se instala una vez, y cada modelo solo cuando lo pides. Son las cifras de un Mac con "
        "Apple Silicon; en otros sistemas cambian, y el widget dice las suyas.")
    m.h3("Dónde queda")
    m.tabla(["Sistema", "Carpeta"], [
        ["macOS", "`Library/Application Support/orange_gualbe_fund`, en tu carpeta de usuario"],
        ["Windows", "`AppData\\Local\\orange_gualbe_fund`, en tu carpeta de usuario"],
        ["Linux", "`.local/share/orange_gualbe_fund`, en tu carpeta de usuario"]], [3, 13.6])
    m.p("Ahí están el motor, los modelos y tus versiones. Si tienes dos Orange en el mismo ordenador, "
        "comparten los modelos; el motor es uno por cada versión de Python.")
    m.h3("Reparar y borrar")
    m.lista("En **Model Explorer**, recuadro «Motor»: «Comprobar y reparar» revisa los ficheros y "
            "descarga solo lo que esté mal; «Borrar…» quita el motor y deja los modelos.",
            "Un modelo se borra en Model Explorer («Borrar de este ordenador…») o en Model Registry.",
            "Si desinstalas el add-on, esa carpeta se queda. Bórrala a mano si no vas a volver.")
    m.recuadro("atencion", "El motor necesita **Python 3.11 o 3.12** y, en Mac, Apple Silicon y macOS 14 o "
               "posterior: no lo hay para los Mac con procesador Intel. Se ha probado en Mac con Apple "
               "Silicon. En Windows y Linux de 64 bits (x86) y con tarjetas NVIDIA debería funcionar, pero "
               "todavía no se ha comprobado.")
    m.h2("2.3. Los ocho widgets")
    m.con_icono([(m._png("icono_" + i), n, d) for i, n, d in WIDGETS])
    m.p("Los cuatro primeros usan modelos tal como se descargan. Los otros cuatro son para crear los "
        "tuyos, llevar sus versiones y comprobar si valen:", junto=True)
    m.figura("wf_mapa", "Mapa de widgets. Todos se entienden con la misma conexión, Foundation Model.",
             14.5)
    m.p("No hace falta empezar por Model Explorer: cada widget trae elegido un modelo de uso libre y "
        "se ofrece a descargarlo.")
    m.h2("2.4. Idioma, ayuda y convenciones")
    m.lista("Los **nombres de los widgets y de las conexiones** están siempre en inglés, como en el "
            "resto de Orange, para que los workflows se puedan compartir. Todo lo demás se ve en "
            "español o en inglés.",
            "El **idioma** se cambia con el selector que hay abajo a la derecha en cualquiera de los "
            "ocho widgets, y vale para todos.",
            "**F1**, o el botón **?** de abajo a la izquierda, abre la ayuda del widget.",
            "**Este manual** se abre desde el menú **Help → Add-on User Manuals → Foundation "
            "Models**. Es la versión web, así que hace falta conexión.",
            "Deja el **ratón encima** de un control para leer qué hace.")
    m.recuadro("nota", "En este manual, los textos entre comillas y en color, como «Entrenar», son "
               "etiquetas de la pantalla. Los nombres de widgets y de conexiones (*Data*, "
               "*Foundation Model*…) se escriben como aparecen en Orange. Los widgets propios de "
               "Orange se muestran en inglés.")
    m.h2("2.5. Cómo se conectan dos widgets")
    m.p("Arrastra desde el arco derecho de un widget hasta el arco izquierdo del otro. Si hay más de "
        "una conexión posible, Orange elige una; para cambiarla o añadir otras, haz **doble clic en "
        "la línea** y arrastra entre las casillas. Un clic en una línea ya dibujada la quita.",
        junto=True)
    m.figura("enlaces", "El cuadro de conexiones de Orange. De Model Trainer salen a la vez el modelo "
             "nuevo y las filas apartadas para medirlo.", 10.5)
    m.h2("2.6. Workflows de ejemplo")
    m.p("El add-on trae cinco workflows ya montados, con sus datos y con notas en inglés y en español "
        "que dicen qué mirar y qué pulsar.")
    m.pasos("Abre el menú **Help → Example Workflows**.",
            "Busca los que empiezan por **Foundation Models**: los demás son de Orange o de otros "
            "add-ons.",
            "Elige uno y pulsa **Open**.",
            "Abre el widget que diga la nota. Si falta algo, pulsa su botón.")
    m.figura("ejemplos", "Los cinco ejemplos en el cuadro Example Workflows.", 11)
    m.tabla(["Ejemplo", "Qué enseña", "Modelo", "Sigue en"], [
        ["**1.** Which models are there for my data?", "Buscar y probar un modelo", "TabICLv2",
         "Ejercicio 1"],
        ["**2.** A table, against CatBoost", "Predecir un valor y compararlo con un método clásico",
         "TabICLv2", "Ejercicios 2 y 3"],
        ["**3.** Forecasts that say how sure they are", "Una serie, y diez a la vez con promociones",
         "Chronos-3 mini", "Ejercicios 4 y 5"],
        ["**4.** Classify images with only twelve labels", "Imágenes convertidas en números",
         "DINOv2 small", "Ejercicio 6"],
        ["**5.** Tune a model, keep its versions and check it", "Ajustar, registrar y evaluar",
         "TabICLv2", "Ejercicios 7 y 9"]], [5.6, 5.6, 2.6, 2.8], 9)
    m.recuadro("nota", "Al abrirlos no se descarga, no se entrena ni se guarda nada: eso ocurre solo al "
               "pulsar los botones. Orange abre una copia sin nombre: cámbiala sin miedo y, si quieres "
               "conservarla, guárdala con **File → Save As…**")


def widgets(m):
    m.h1("3. Los ocho widgets, control a control")
    m.p("Cada apartado enseña el widget con sus controles numerados y dice para qué sirve cada uno. Si "
        "prefieres aprender haciendo, ve a los ejercicios del capítulo 5 y vuelve aquí cuando lo "
        "necesites.")
    m.recuadro("nota", "Todos los widgets que usan modelos tienen arriba el mismo recuadro: la lista de "
               "modelos (con ✓ si ya está descargado), la etiqueta con su licencia y, si falta algo, "
               "el botón que lo consigue. «Calcular en» elige entre la tarjeta gráfica y el "
               "procesador; «Lo más rápido» acierta casi siempre.")

    # - Model Explorer -
    m.h2("3.1. Model Explorer")
    m.p("**¿Qué modelo puedo usar?**", junto=True)
    m.tabla(["Conexión", "Nombre", "Contenido"], [
        ["Entrada", "Data", "Opcional: tus datos, para ver qué modelos los admiten y probarlos."],
        ["Salida", "Foundation Model", "El modelo elegido, para los demás widgets."],
        ["Salida", "Catalogue", "Una tabla con los modelos que se ven."]], [2.4, 4.2, 10.0])
    m.figura("cap2_explorer", "Model Explorer, sin nada instalado y con una tabla conectada.",
             marcas=("caja:Filtro", "caja:Tus datos", "caja:Motor", "map", "cards", "details",
                     "go_button", "tabs"))
    m.leyenda(
        ("Filtro", "Por palabras, datos, tarea y licencia. «Cabe en mi ordenador» es una estimación; "
         "«Ya descargados» deja solo los que tienes."),
        ("Tus datos", "Cuántos de los modelos que se ven admiten los datos conectados."),
        ("Motor", "Instalarlo, repararlo o borrarlo, y cuánto ocupa."),
        ("Mapa", "Cada modelo, por su tamaño y su fecha. Verde, uso libre; naranja, solo "
         "investigación. Cuadrado, tablas; triángulo, series; círculo, imágenes. Relleno, ya "
         "descargado."),
        ("Fichas", "Los mismos modelos en una lista. Atenuados, los que no valen para tus datos."),
        ("Detalles", "Para qué vale, licencia, condiciones y con qué se entrenó."),
        ("Botones", "«Descargar y usar» trae el modelo, y el motor si falta. Con el modelo "
         "descargado aparece «Probar con mis datos»."),
        ("Pestañas", "«Modelos revisados» son los 20 comprobados con este add-on. «Más en Hugging "
         "Face» busca entre miles de otros autores."))
    m.figura("ej1_dentro", "«Mirar por dentro» dibuja las capas de un modelo y cuánto ocupa cada una.", 7.6,
             recorte=("anatomy",), margen=8, partida=True)
    m.recuadro("consejo", "El mapa no ordena los modelos de mejor a peor, porque eso depende de los "
               "datos. Elige uno pequeño que los admita y pulsa «Probar con mis datos».")
    m.recuadro("atencion", "Los modelos de «Más en Hugging Face» no están revisados. *Usable* dice si el "
               "add-on conoce su familia y si sus pesos vienen en un formato seguro, no si aciertan.")

    # - Foundation Learner -
    m.h2("3.2. Foundation Learner")
    m.p("**Clasificar o predecir un valor, sin ajustar nada.**", junto=True)
    m.tabla(["Conexión", "Nombre", "Contenido"], [
        ["Entrada", "Data", "Una tabla con objetivo. También vale con imágenes."],
        ["Entrada", "Foundation Model", "Opcional: de Model Explorer, Trainer o Registry."],
        ["Salida", "Learner", "Para Test and Score y otros widgets que admitan un *Learner*."],
        ["Salida", "Model", "Para Predictions y Save Model."],
        ["Salida", "Predictions", "Tus datos con una predicción para cada fila."]], [2.4, 4.2, 10.0])
    m.figura("ej2_fl", "Foundation Learner con los datos housing.",
             marcas=("caja:Modelo", "caja:Opciones", "caja:Probarlo con estos datos", "note", "views"))
    m.leyenda(
        ("Modelo", "La lista solo ofrece los que valen para los datos."),
        ("Opciones", "El nombre con el que saldrá en Test and Score, y dónde se calcula."),
        ("Probarlo con estos datos", "Predice cada fila con un modelo que no la ha visto. Con muchas "
         "filas, usa 2.000 al azar, si no eliges todas."),
        ("Resultado", "El modelo junto a referencias sencillas, y una frase que lo resume."),
        ("Gráfico", "Lo predicho frente a lo real. Al clasificar es una matriz de confusión."))
    m.recuadro("atencion", "Un modelo de tablas guardado con **Save Model** lleva dentro los datos de los "
               "que aprendió. No lo compartas si no puedes compartir esos datos.")

    # - Foundation Forecaster -
    m.h2("3.3. Foundation Forecaster")
    m.p("**¿Qué viene después?**", junto=True)
    m.tabla(["Conexión", "Nombre", "Contenido"], [
        ["Entrada", "Time series", "Una tabla con una columna de fechas y una o más de valores."],
        ["Entrada", "Future covariates", "Opcional: lo que ya sabes del futuro, como los festivos."],
        ["Entrada", "Foundation Model", "Opcional."],
        ["Salida", "Forecast", "Una fila por paso, con el pronóstico y los extremos del intervalo."],
        ["Salida", "Time series model", "Para Model Evaluation, si tienes Orange3-Timeseries."]],
        [2.4, 4.2, 10.0])
    m.figura("ej5_con", "Foundation Forecaster con las ventas de diez tiendas.",
             marcas=("target_list", "covariate_list", "group_combo", "caja:Pronóstico", "test_check",
                     "series_combo", "chart", "note"))
    m.leyenda(
        ("Columnas que pronosticar", "Marca una o varias."),
        ("Covariables", "Columnas que ayudan. Si conoces su futuro, el modelo también lo usa."),
        ("Una serie por cada", "La columna que separa las series, como la tienda."),
        ("Pronóstico", "Cuántos pasos, qué intervalo y dónde se calcula."),
        ("Probarlo con el final", "Esconde los últimos pasos, los pronostica y mira cuánto falla."),
        ("Serie", "Cuál se dibuja."),
        ("Gráfico", "Gris, lo conocido; azul, el pronóstico; naranja, la prueba. Se amplía con la "
         "rueda."),
        ("Resultado", "El error junto al de repetir el último valor o el último ciclo."))

    # - Foundation Embeddings -
    m.h2("3.4. Foundation Embeddings")
    m.p("**¿Qué imágenes se parecen?**", junto=True)
    m.tabla(["Conexión", "Nombre", "Contenido"], [
        ["Entrada", "Data", "Opcional: una tabla con una columna de imágenes, como la de Import "
         "Images."],
        ["Entrada", "Foundation Model", "Opcional."],
        ["Salida", "Embeddings", "Una fila por imagen, con una columna por número."],
        ["Salida", "Selected Data", "Las imágenes que elijas en el mapa."],
        ["Salida", "Skipped Images", "Las que no se han podido leer, con el motivo."]],
        [2.4, 4.2, 10.0])
    m.figura("ej6_mapa", "Foundation Embeddings con 60 dibujos.", 14.5,
             marcas=("caja:Imágenes", "caja:Modelo", "method_combo", "color_combo", "side_slider",
                     "whole_button", "map", "note"))
    m.leyenda(
        ("Imágenes", "Elige una carpeta. Si tiene subcarpetas, cada una es una clase."),
        ("Modelo", "Cuál, dónde se calcula y «Calcular»."),
        ("Colocarlas", "*Rápido (PCA)* o *Por grupos (t-SNE)*. En t-SNE, la distancia entre grupos "
         "lejanos no significa nada."),
        ("Color", "La columna que da color al marco."), ("Tamaño", "El de las miniaturas."),
        ("Ver todo el mapa", "Vuelve a la vista completa."),
        ("Mapa", "Donde no cabe una miniatura hay un punto. Arrastra para seleccionar y muévete con "
         "el botón derecho."),
        ("Notas", "Si la imagen más parecida es de la misma clase, y cuánto conserva el mapa."))
    m.p("Admite JPEG, PNG, GIF, BMP, TIFF, WebP y HEIC, el de las fotos del iPhone.")

    # - Model Designer -
    m.h2("3.5. Model Designer")
    m.p("**Dibujar un modelo antes de entrenarlo.** No necesita el motor.", junto=True)
    m.tabla(["Conexión", "Nombre", "Contenido"], [
        ["Entrada", "Foundation Model", "Opcional: el modelo que quieres ajustar."],
        ["Entrada", "Data", "Opcional: para proponer lo que va con tus datos y calcular el tiempo."],
        ["Salida", "Model Design", "El diseño, para Model Trainer."]], [2.4, 4.2, 10.0])
    m.figura("ej8_diseno", "Una red convolucional pequeña.", 12.5,
             marcas=("caja:Plantilla", "caja:Tamaño", "diagram", "numbers_note"))
    m.leyenda(
        ("Plantilla", "Cuatro redes propias (tablas, series y dos de imágenes) o el ajuste de un "
         "modelo descargado."),
        ("Tamaño", "Tres combinaciones probadas."),
        ("Diagrama", "De la entrada a la salida. Cada recuadro dice qué hace, cuánto ocupa y permite "
         "cambiar sus números."),
        ("Lo que cuesta", "Parámetros, disco, memoria y tiempo. Son estimaciones: la memoria es un "
         "máximo y el tiempo se corrige cuando entrenas."))
    m.recuadro("consejo", "Si algo no cuadra, el widget lo dice en rojo y no envía el diseño. Para "
               "empezar, elige *Mini*: tardarás menos en descubrir si la idea sirve.")

    # - Model Trainer -
    m.h2("3.6. Model Trainer")
    m.p("**Entrenar con tus datos, y saber si ha servido.**", junto=True)
    m.tabla(["Conexión", "Nombre", "Contenido"], [
        ["Entrada", "Data", "Los datos de los que aprende."],
        ["Entrada", "Validation Data", "Opcional: las filas con las que decidir cuándo parar."],
        ["Entrada", "Foundation Model", "Opcional: el modelo que se ajusta."],
        ["Entrada", "Model Design", "Opcional: un diseño de Model Designer."],
        ["Salida", "Foundation Model", "La versión nueva."],
        ["Salida", "Held-out Data", "Las filas que el modelo no ha visto, para medirlo."],
        ["Salida", "Training History", "La curva, como tabla."]], [2.4, 4.2, 10.0])
    m.figura("ej7_curva", "Model Trainer, al terminar un ajuste.",
             marcas=("caja:Qué se entrena", "caja:Los datos", "caja:Cómo aprende", "go_button", "tabs",
                     "chart"))
    m.leyenda(
        ("Qué se entrena", "«Pequeños ajustes (LoRA)» es lo habitual; «Solo la salida» cambia las "
         "últimas capas; «Desde cero» entrena una red tuya."),
        ("Los datos", "«Apartar»: la parte que se guarda para medir al final. «Sin separar»: la columna "
         "cuyas filas van siempre juntas, como el paciente."),
        ("Cómo aprende", "Los números salen propuestos. Marca «Elegir yo los números» para "
         "cambiarlos."),
        ("Entrenar", "Mientras entrena, aquí están «Pausa» y «Terminar ya»."),
        ("Pestañas", "«Resultado» compara el modelo nuevo con el de antes. «Sin acabar» guarda los "
         "entrenamientos en pausa."),
        ("Curvas", "Azul, la validación, que es la que importa. Gris, aquello de lo que aprende. "
         "Verde, el mejor momento, que es el que se guarda."))
    m.lista("**Puedes cerrar Orange a medias.** El entrenamiento sigue desde el último punto guardado, "
            "como mucho un minuto antes, con los mismos datos y ajustes.",
            "**Si no mejora en la validación, no se guarda nada**, y el widget lo dice.",
            "**Se pueden ajustar** TabICLv2, Chronos-2, DINOv2, DINOv3 y los modelos de imágenes de la "
            "familia timm. Chronos-3, TabPFN, SigLIP, TimesFM y TabFM, de momento, no.")

    # - Model Registry -
    m.h2("3.7. Model Registry")
    m.p("**¿Qué modelos tengo, y cuál uso?**", junto=True)
    m.tabla(["Conexión", "Nombre", "Contenido"], [
        ["Entrada", "Foundation Model", "Opcional: para ir directamente a ese."],
        ["Salida", "Foundation Model", "El elegido."],
        ["Salida", "Versions", "Una tabla con todos."]], [2.4, 4.2, 10.0])
    m.figura("ej9_vuelta", "Model Registry con cuatro modelos descargados y dos versiones propias.",
             marcas=("caja:Esta versión", "caja:Desde un fichero", "tree", "tabs", "details", "curve",
                     "notes"))
    m.leyenda(
        ("Esta versión", "Su estado y lo que puedes hacer con ella. Si algo no se puede, dice por "
         "qué."),
        ("Desde un fichero", "Traer un modelo exportado (`.fundmodel`)."),
        ("Árbol", "Cada versión cuelga de aquella de la que sale. *Última evaluación* lleva al lado la "
         "referencia: en verde si la mejora; en naranja, si no o si puede ser azar."),
        ("Pestañas", "«Ficha», «Comparar» con otra versión y «Espacio en disco»."),
        ("Ficha", "Cómo se hizo y de qué datos aprendió."), ("Curva", "La de su entrenamiento."),
        ("Tus notas", "Lo que quieras recordar de ella."))
    m.tabla(["Estado", "Qué significa", "Cómo se llega"], [
        ["Borrador", "Recién entrenada o importada", "Solo"],
        ["Validada", "La has medido aquí y la das por buena", "«Marcar como validada»"],
        ["Activa", "La que usas de ese modelo; solo hay una", "«Activar»"],
        ["Archivada", "Sigue funcionando donde se use, pero no sale en las listas", "«Archivar»"]],
        [2.8, 8.2, 5.6])

    # - Foundation Evaluation -
    m.h2("3.8. Foundation Evaluation")
    m.p("**¿Es mejor que algo sencillo, con mis datos?**", junto=True)
    m.tabla(["Conexión", "Nombre", "Contenido"], [
        ["Entrada", "Data", "Una tabla con un objetivo, imágenes con su clase o series."],
        ["Entrada", "Foundation Model", "Opcional: uno o varios modelos."],
        ["Salida", "Evaluation Results", "Para Confusion Matrix, ROC Analysis… No con series."],
        ["Salida", "Scores", "Una tabla con las cifras."]], [2.4, 4.2, 10.0])
    m.figura("ej3_resultado", "Foundation Evaluation, con el resultado.", 12.8,
             marcas=("caja:Modelos", "caja:Cómo dividir los datos", "time_note", "go_button", "tabs",
                     "main_combo", "result_note"))
    m.leyenda(
        ("Modelos", "Los conectados o, si no hay ninguno, el que elijas."),
        ("Cómo dividir los datos", "Partes y repeticiones, o pasos y orígenes si son series. «Sin "
         "separar» mantiene juntas las filas de un mismo paciente o tienda."),
        ("Tiempo", "Lo que tardará, más o menos. No empieza solo."),
        ("Evaluar", "Se puede parar y seguir. Si añades otro modelo, solo se calcula ese."),
        ("Pestañas", "«Resultado», «Gráfico» y «Evaluaciones guardadas»."),
        ("Medida", "La que decide cuál es mejor."),
        ("Resultado", "Una frase y tres tablas: las cifras, la mejora con su seguridad y el coste."))
    m.p("Compara siempre con la clase más frecuente (o la media), con una regresión y con CatBoost; en "
        "series, con repetir el último valor o el último ciclo y con un suavizado exponencial.")


def modelos(m):
    m.h1("4. Elegir modelo y entender su licencia")
    m.h2("4.1. ¿Cuál elijo?")
    m.tabla(["Tienes…", "Empieza por…", "Si se queda corto…"], [
        ["Una tabla", "**TabICLv2**. Va bien de 300 a 100.000 filas y hasta 100 columnas",
         "Ajústalo (ejercicio 7)"],
        ["Series temporales", "**Chronos-3 mini**", "Chronos-3 small o base; Chronos-2 small si quieres "
         "ajustarlo"],
        ["Imágenes", "**DINOv2 small**", "DINOv2 base, o ajústalo"],
        ["Un ordenador muy modesto", "Chronos-3 tiny (50 MB), MobileNetV4 small (15 MB)", "–"]],
        [4.0, 7.2, 5.4])
    m.recuadro("consejo", "Un modelo mayor no siempre acierta más, y siempre tarda más y pide más "
               "memoria. Prueba primero el pequeño y mide los dos con Foundation Evaluation.")
    m.h2("4.2. Qué significa cada etiqueta")
    m.tabla(["Etiqueta", "Qué quiere decir"], [
        ["«Uso libre», en verde", "Puedes usarlo para lo que quieras, también en una empresa, y "
         "compartirlo si conservas su licencia."],
        ["«Solo investigación», en naranja", "Su licencia pone límites, casi siempre al uso comercial. Los verás antes de "
         "descargar y tendrás que aceptarlos."]], [5.2, 11.4])
    m.lista("La etiqueta **se hereda**: una versión ajustada a partir de un modelo restringido lo está "
            "también.",
            "Si la licencia **prohíbe distribuir** el modelo, el widget avisa al exportarlo: el "
            "fichero es solo para ti.",
            "La etiqueta resume; **lo que obliga es el texto completo**, que siempre tienes a un clic.",
            "Un modelo revisado se reconoce por el contenido exacto de sus ficheros. Si alguien los ha "
            "modificado, el add-on solo puede enseñar la licencia que declara el fichero.")
    m.h2("4.3. Los modelos de uso libre")
    m.tabla(["Modelo", "Para", "Tamaño", "Licencia", "Entrenado con", "Ajuste"], [
        ["**TabICLv2**", "Tablas", "225 MB", "BSD-3", "Tablas sintéticas", "Sí"],
        ["**Chronos-3** tiny, mini, small y base", "Series", "50, 93, 311 y 947 MB", "Apache 2.0",
         "Series públicas y sintéticas", "No"],
        ["**Chronos-2** small y normal", "Series", "112 y 478 MB", "Apache 2.0",
         "Colecciones públicas de series", "Sí"],
        ["**DINOv2** small y base", "Imágenes", "88 y 346 MB", "Apache 2.0",
         "142 millones de imágenes sin etiquetas", "Sí"],
        ["**SigLIP 2** base", "Imágenes", "1,5 GB", "Apache 2.0", "Imágenes con su texto (WebLI)", "No"],
        ["**MobileNetV4** small", "Imágenes", "15 MB", "Apache 2.0", "ImageNet-1k", "Sí"],
        ["**EfficientNet-B0**", "Imágenes", "21 MB", "Apache 2.0", "ImageNet-1k", "Sí"],
        ["**ViT-Tiny**", "Imágenes", "39 MB", "Apache 2.0", "ImageNet-21k", "Sí"],
        ["**ResNet-50**", "Imágenes", "102 MB", "Apache 2.0", "ImageNet-1k", "Sí"]],
        [4.0, 1.9, 2.8, 2.1, 4.2, 1.6], 8.5)
    m.h2("4.4. Los modelos con restricciones")
    m.p("Este manual los describe, pero no los usa en los ejercicios.")
    m.tabla(["Modelo", "Para", "Tamaño", "Qué permite su licencia, en resumen"], [
        ["**TabPFN-3.5 Fast** y **TabPFN-3**", "Tablas", "334 y 446 MB", "Investigación y pruebas, "
         "actuando con fines profesionales. Sus predicciones no pueden servir para entrenar un "
         "modelo competidor. Pide iniciar sesión"],
        ["**TabFM 1.1**", "Tablas", "1,65 GB", "Investigación y pruebas sin fin comercial. Ni el "
         "modelo ni lo ajustado con él se pueden compartir"],
        ["**TimesFM 3.0**", "Series", "1,32 GB", "Lo mismo que TabFM"],
        ["**DINOv3 ViT-S**", "Imágenes", "86 MB", "Licencia propia de Meta: hay usos prohibidos y, si "
         "publicas con él, debes decirlo"],
        ["**ConvNeXt V2 nano**", "Imágenes", "62,5 MB", "Usar, cambiar y compartir citando a sus "
         "autores, nunca con fines comerciales"]], [3.8, 1.9, 2.5, 8.4], 9)
    m.recuadro("atencion", "Esto es un resumen para orientarte, no un consejo legal. Antes de usar uno de "
               "estos modelos, lee su licencia entera.")
    m.figura("cap3_dinov3-vit-small", "Un modelo restringido: la etiqueta, el resumen de sus condiciones y "
             "el enlace al texto completo.", 7, recorte=("details", "box"), margen=8)
    m.h2("4.5. TabPFN: iniciar sesión")
    m.p("Los autores de TabPFN, Prior Labs, piden una cuenta. La abres tú, en su web; el "
        "add-on ni ve ni guarda tu contraseña.")
    m.pasos("En **Model Explorer**, elige TabPFN-3.5 Fast o TabPFN-3 y lee sus condiciones.",
            "Pulsa «Iniciar sesión y descargar…» (o «Instalar e iniciar sesión…», si falta el "
            "motor).",
            "Se abre tu navegador en la web de Prior Labs. Crea una cuenta o inicia sesión, y acepta "
            "allí la licencia.",
            "Vuelve a Orange: la descarga sigue sola.")
    m.figura("cap3_tabpfn-3", "TabPFN-3 en Model Explorer: sus condiciones y el aviso de que se abrirá el "
             "navegador.", 7, recorte=("details", "box"), margen=8)
    m.p("La sesión la guarda la biblioteca de Prior Labs en la carpeta `.cache/tabpfn` de tu usuario. "
        "Para cerrarla, borra esa carpeta. TabPFN necesita además una parte del motor que los demás no "
        "usan: con ella, el motor descarga 291 MB y ocupa 1,1 GB.")
    m.recuadro("nota", "El inicio de sesión se ha probado con un servidor de pruebas, no con el real. Si "
               "su web cambia, puede fallar: en ese caso, usa TabICLv2, que no pide nada.")


def lectura(m):
    m.h1("6. Cómo leer los resultados")
    m.h2("6.1. Las medidas")
    m.tabla(["Medida", "Mejor", "Qué dice"], [
        ["**Acierto** (CA)", "Alto", "De cada 100 filas, cuántas se clasifican bien. Engaña si una clase "
         "abunda mucho."],
        ["**AUC**", "Alto", "Si ordena bien los casos. 0,5 es echarlo a suertes; 1, perfecto."],
        ["**Pérdida logarítmica**", "Bajo", "Castiga equivocarse con mucha seguridad."],
        ["**RMSE**", "Bajo", "Error típico, en las unidades del objetivo. Pesan más los errores "
         "grandes."],
        ["**MAE**", "Bajo", "Error medio, en las mismas unidades."],
        ["**R²**", "Alto", "Cuánto de lo que varía el objetivo se explica. 0 es decir siempre la "
         "media."],
        ["**MASE**", "Bajo", "En series, el error frente al cambio habitual de un paso al siguiente. "
         "Por debajo de 1, falla menos que ese cambio."],
        ["**Cobertura**", "La pedida", "Cuántos valores caen en el intervalo. Si pides el 80 %, debería "
         "rondar el 80 %."]], [4.0, 2.0, 10.6])
    m.h2("6.2. Lee siempre la referencia")
    m.p("Un acierto del 90 % puede ser magnífico o ridículo: si el 90 % de los casos son de la misma "
        "clase, decir siempre esa ya lo consigue. Por eso cada cifra va junto a la de algo sencillo. "
        "Si el modelo no la mejora, quédate con lo sencillo.")
    m.h2("6.3. ¿Mejora de verdad o por suerte?")
    m.p("Dos modelos nunca dan la misma cifra. Lo que importa es si la diferencia se mantiene al "
        "repartir los datos de otra manera.")
    m.figura("ej3_resultado", "La frase, las cifras y la tabla de mejoras.", 12.5,
             recorte=("main_combo", "result_note"), margen=8)
    m.tabla(["El intervalo del 95 % y p", "Cómo leerlo"], [
        ["Entero por encima de 0, y p menor que 0,05", "**Mejora demostrada** con estos datos. Mira "
         "también si es lo bastante grande para que te importe."],
        ["Incluye el 0", "**Puede ser azar.** No prueba que sean iguales: faltan datos para saberlo."],
        ["Entero por debajo de 0", "**Es peor** que la referencia."],
        ["Sin p", "Hay menos de 5 cortes o de 8 series. No basta para concluir."]], [6.2, 10.4])
    m.p("Con varias comparaciones a la vez, los valores p se corrigen: cuantas más pruebas haces, más "
        "fácil es que una salga bien por casualidad.")
    m.h2("6.4. El color de la frase")
    m.tabla(["Color", "Quiere decir"], [
        ["Verde", "Mejora a la mejor referencia y no parece casualidad."],
        ["Naranja", "La diferencia puede deberse al azar, el modelo no mejora o ya conocía las filas."]],
        [3.2, 13.4])
    m.h2("6.5. ¿Acierta tanto como dice?")
    m.p("Un modelo que dice “90 % seguro” debería acertar 9 de cada 10 veces. El gráfico de Foundation "
        "Evaluation lo comprueba: cerca de la diagonal, puedes creer sus porcentajes; por debajo, "
        "está más seguro de lo que debería. Con valores y series se mira la cobertura del intervalo.")
    m.h2("6.6. Las cifras no coinciden con las de Test and Score")
    m.p("Es normal. Foundation Evaluation calcula la medida en cada corte y hace la media; Test and "
        "Score junta antes todas las filas. Además, los repartos son otros. En *housing* y TabICLv2, el "
        "RMSE es 2,72 en uno y 2,69 en el otro. **Compara los modelos dentro del mismo widget.**")
    m.h2("6.7. Seis reglas para no engañarte")
    m.pasos("**No midas con lo que ha aprendido.** Usa *Held-out Data* de Model Trainer.",
            "**Mantén juntos los grupos**: pacientes, tiendas o máquinas van enteros a una sola parte.",
            "**Mira la referencia** antes que la cifra.",
            "**No elijas por una diferencia que puede ser azar.** Quédate con lo más sencillo.",
            "**Aparta antes de transformar.** Si normalizas o seleccionas columnas con todos los "
            "datos, ya has visto el examen.",
            "**Desconfía de los datos famosos.** El modelo puede haberlos visto al entrenarse. El widget "
            "dice con qué se entrenó cada uno.")


def problemas(m):
    m.h1("7. Mensajes y problemas frecuentes")
    m.h2("7.1. Instalar y descargar")
    m.tabla(["Mensaje o problema", "Qué hacer"], [
        ["«Falta el motor…»", "Pulsa el botón del recuadro. Solo hace falta una vez."],
        ["«Todavía no hay motor para este sistema y esta versión de Python…»", "Hace falta un Orange con "
         "Python 3.11 o 3.12, y no vale un Mac con procesador Intel: véase el apartado 2.2."],
        ["«El motor está dañado…»", "Pulsa «Reparar el motor»: descarga solo lo que está mal."],
        ["«No hay conexión con…» o «Se ha perdido la conexión…»", "Revisa la red y vuelve a "
         "intentarlo: lo descargado se conserva. En una red de empresa, pregunta si está bloqueado el "
         "sitio que nombra el mensaje. Con el motor y el modelo descargados ya no hace falta red."],
        ["«No hay espacio libre suficiente…»", "Libera espacio con «Limpiar…» en Model Registry, "
         "pestaña «Espacio en disco», o borra modelos que no uses."],
        ["«Este add-on todavía no sabe usar…»", "Es un modelo de una familia que no se conoce. Marca "
         "«Solo los que puedo usar» en la búsqueda."],
        ["Hugging Face pide esperar", "Limita cuántas veces se le pregunta. El widget dice cuánto "
         "falta."]], [6.4, 10.2], 9)
    m.h2("7.2. Memoria y tiempo")
    m.tabla(["Mensaje o problema", "Qué hacer"], [
        ["«Necesita unos… GB de memoria…»", "Elige un modelo menor o cierra otras aplicaciones."],
        ["«La GPU se ha quedado sin memoria…»", "En «Calcular en» elige «Procesador», o usa menos "
         "datos."],
        ["«Este entrenamiento necesita unos… GB…»", "Un entrenamiento puede usar hasta el 40 % de la "
         "memoria. Baja las filas o imágenes por paso, el lado de la imagen o el tamaño de la red."],
        ["Tarda mucho", "La primera vez se carga el modelo. Después, prueba con «Menos filas, al "
         "azar» o con un modelo menor."],
        ["«…tiene límites recomendados»: demasiadas columnas", "Elige las que importan con **Rank** o "
         "**Select Columns**. Hazlo sin mirar las filas con las que vayas a medir."]],
        [6.4, 10.2], 9)
    m.h2("7.3. Los datos")
    m.tabla(["Mensaje o problema", "Qué hacer"], [
        ["«Los datos no tienen objetivo…»", "Márcalo con **Select Columns**."],
        ["«Para probar un modelo hacen falta al menos… filas…»", "Reúne más datos: con tan pocos, la "
         "prueba no diría nada."],
        ["«… filas repiten un instante…»", "Hay varias series mezcladas. Elige la columna que las separa "
         "en «Una serie por cada»."],
        ["«Faltan… pasos en los datos…»", "Hay fechas que no están. El modelo las trata como huecos."],
        ["«… solo se usa su pasado»", "A esa covariable le falta algún valor futuro. Complétalo si lo "
         "conoces."],
        ["«En este ordenador no se sabe dónde está la carpeta…»", "El workflow viene de otro "
         "ordenador. Vuelve a elegir la carpeta de imágenes."],
        ["«… imágenes no se pueden usar y se quedan fuera…»", "Mira *Skipped Images*: dice el motivo "
         "de cada una."]], [6.4, 10.2], 9)
    m.h2("7.4. Entrenar y evaluar")
    m.tabla(["Mensaje o problema", "Qué hacer"], [
        ["«No se puede concluir nada: puede que los modelos ya conozcan estas filas»", "Estás midiendo "
         "con lo que ha aprendido. Conecta *Held-out Data* de Model Trainer."],
        ["En Test and Score, la versión ajustada falla", "Es a propósito, por lo mismo. Dale filas que "
         "no haya visto."],
        ["«Entrenarlo no ha mejorado el modelo…»", "No se guarda nada. Usa el original, o prueba con "
         "más datos."],
        ["«No están en la lista, porque no se pueden ajustar…»", "Elige uno que se pueda: véase el "
         "apartado 4.3."],
        ["«Puede deberse al azar»", "No es un error: véase el apartado 6.3."],
        ["No me deja validar una versión", "Antes hay que medirla en este ordenador con Foundation "
         "Evaluation y filas nuevas, y guardar esa evaluación."],
        ["No me deja borrar un modelo", "Otra versión sale de él, o se está usando. El widget dice "
         "cuál es el caso."],
        ["He cambiado un ajuste y el entrenamiento en pausa no está", "Es otro entrenamiento. El de "
         "antes sigue en «Sin acabar», y desde ahí puedes recuperar sus ajustes."]], [6.4, 10.2], 9)
    m.recuadro("atencion", "El add-on reconoce las filas que un modelo ya ha visto, pero no siempre. Si las "
               "normalizas o transformas antes, son otros números y no las reconoce. Y una versión "
               "importada solo se da cuenta cuando son muchas. Que no avise no demuestra que las filas "
               "sean nuevas.")
    m.h2("7.5. Si algo sigue fallando")
    m.pasos("En Model Explorer, pulsa «Comprobar y reparar».",
            "Prueba con «Calcular en: Procesador». Si así funciona, el problema es de la tarjeta "
            "gráfica.",
            "Cierra Orange y vuelve a abrirlo.",
            "Cuéntalo en https://github.com/gualbe/orange_gualbe_fund/issues, con el mensaje exacto, tu "
            "sistema y la versión del add-on. No adjuntes datos que no puedas compartir.")


def apendices(m):
    m.h1("Apéndice A. Uso desde Python")
    m.p("Todo lo que hacen los widgets se puede hacer desde un programa, o desde el widget **Python "
        "Script**. Este hace lo mismo que los ejercicios 2 y 3:")
    with open(os.path.join(AQUI, "apendice_python.py"), encoding="utf-8") as f:
        m.codigo(f.read().split("# --\n", 1)[1])
    m.p("Ejecútalo con el Python de Orange. La primera vez, `prepare` instala el motor y descarga el "
        "modelo. La última línea cierra el proceso en el que trabaja el motor. Con los modelos ya "
        "descargados, el programa da un RMSE de 2,91 en la validación cruzada de Orange y, en la "
        "evaluación, 2,72 para TabICLv2, 3,09 para CatBoost, 4,89 para la regresión lineal y 9,19 "
        "para la media.")
    m.tabla(["Módulo", "Para qué"], [
        ["`api`", "`Models` (almacén, motor y catálogo), `ModelRef`, `default`, `pending`, `prepare`, "
         "`Design`"],
        ["`learner`", "`FoundationLearner`, compatible con Orange"],
        ["`forecaster`", "`forecast`, para series"], ["`images`", "`embed`, para imágenes"],
        ["`evaluate`", "`Setup`, `Plan` y `Evaluation`: medir con cortes y referencias"],
        ["`fitting`", "`Setup` y `Fitting`: entrenar sin fugas y medir al final"]], [3.4, 13.2])
    m.recuadro("nota", "Los nombres de este apéndice son los de la versión %s y pueden cambiar en "
               "versiones posteriores." % VERSION)

    m.h1("Apéndice B. Glosario")
    m.tabla(["Término", "Qué es"], [
        ["Ajustar (*fine-tuning*)", "Seguir entrenando un modelo ya entrenado, con datos tuyos."],
        ["Azar, valor p", "Con qué facilidad saldría una diferencia así, o mayor, si no hubiera "
         "ninguna."],
        ["Contexto", "Cuánto pasado de una serie, o cuántas filas, puede leer un modelo de una vez."],
        ["Corte", "Un reparto de los datos entre aprender y medir."],
        ["Covariable", "Una columna que ayuda a pronosticar otra."],
        ["Datos apartados (*held-out*)", "Los que el modelo no ve hasta el final, para medirlo."],
        ["Embedding, representación", "La lista de números con la que un modelo describe una imagen."],
        ["Fuga de datos", "Que al aprender se cuele información de lo que luego se mide."],
        ["Horizonte", "Cuántos pasos hacia delante se pronostican."],
        ["Intervalo del 80 %", "Los límites entre los que debería caer 8 de cada 10 veces."],
        ["LoRA", "Ajustar añadiendo unos pocos números junto a las capas, sin tocar las originales."],
        ["Modelo base", "Aquel del que parte una versión ajustada."],
        ["Modelo fundacional", "Uno entrenado con muchísimos datos generales y que sirve para muchas "
         "tareas."],
        ["Motor", "Las bibliotecas que hacen funcionar los modelos, aparte de Orange."],
        ["Origen", "El punto en el que se corta una serie para probar un pronóstico."],
        ["Parámetros, pesos", "Los números que un modelo ha aprendido. 56,1 M son 56,1 millones."],
        ["Paso", "Cada vez que el modelo mira unos ejemplos y se corrige un poco; en series, cada "
         "momento de tiempo."],
        ["Procesador y tarjeta gráfica (GPU)", "Dónde se calcula. La tarjeta suele ser más rápida con "
         "modelos grandes."],
        ["Referencia", "Un método sencillo con el que comparar."],
        ["Semilla", "El número que fija los repartos al azar, para poder repetirlos."],
        ["Sobreajuste", "Aprenderse los ejemplos de memoria y fallar con los nuevos."],
        ["Validación", "Los datos con los que se decide cuándo dejar de entrenar."]], [5.0, 11.6], 9)

    m.h1("Apéndice C. Créditos, licencias y referencias")
    m.h2("Autoría y licencia", indice=False)
    m.p("orange_gualbe_fund y este manual son obra de **Gualberto Asencio Cortés**. El add-on es "
        "software libre con licencia GPL-3.0-or-later, con los términos adicionales que recoge el "
        "archivo `NOTICE`. No incluye ningún modelo ni el motor: se descargan cuando los pides, cada uno "
        "con su licencia. Orange Data Mining y sus iconos son del Laboratorio de Bioinformática de la "
        "Universidad de Liubliana.")
    m.h2("Datos de los ejercicios", indice=False)
    m.lista("**heart_disease** y **housing** vienen con Orange.",
            "**co2-mauna-loa**: medias mensuales calculadas a partir de las medidas semanales de C. D. "
            "Keeling y T. P. Whorf (Scripps Institution of Oceanography, 2004), de dominio público, tal "
            "como las distribuye statsmodels.",
            "**shop-sales** y **drawings**: ventas y dibujos inventados para este add-on.")
    m.h2("Para saber más", indice=False)
    m.lista("Este manual, desde Orange: menú **Help → Add-on User Manuals → Foundation Models**.",
            "Código, versiones e incidencias: https://github.com/gualbe/orange_gualbe_fund",
            "Paquete: https://pypi.org/project/orange-gualbe-fund/")
    m.h2("Referencias", indice=False)
    m.lista("Ansari, A. F. et al. (2024). Chronos: Learning the Language of Time Series. *Transactions on "
            "Machine Learning Research*. https://arxiv.org/abs/2403.07815",
            "Bommasani, R. et al. (2021). On the Opportunities and Risks of Foundation Models. "
            "https://arxiv.org/abs/2108.07258",
            "Demšar, J. et al. (2013). Orange: Data Mining Toolbox in Python. *Journal of Machine "
            "Learning Research*, 14, 2349–2353. https://orangedatamining.com/",
            "Hollmann, N. et al. (2025). Accurate predictions on small data with a tabular foundation "
            "model. *Nature*, 637, 319–326. https://doi.org/10.1038/s41586-024-08328-6",
            "Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian "
            "Journal of Statistics*, 6(2), 65–70.",
            "Hu, E. J. et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR*. "
            "https://arxiv.org/abs/2106.09685",
            "Hyndman, R. J. y Koehler, A. B. (2006). Another look at measures of forecast accuracy. "
            "*International Journal of Forecasting*, 22(4), 679–688.",
            "Nadeau, C. y Bengio, Y. (2003). Inference for the Generalization Error. *Machine Learning*, "
            "52, 239–281.",
            "Oquab, M. et al. (2024). DINOv2: Learning Robust Visual Features without Supervision. "
            "*Transactions on Machine Learning Research*. https://arxiv.org/abs/2304.07193",
            "Prokhorenkova, L. et al. (2018). CatBoost: unbiased boosting with categorical features. "
            "*NeurIPS*. https://arxiv.org/abs/1706.09516",
            "Qu, J. et al. (2025). TabICL: A Tabular Foundation Model for In-Context Learning on Large "
            "Data. *ICML*. https://arxiv.org/abs/2502.05564")
    m.p("La página de cada modelo, con su artículo y su licencia, se abre desde su ficha en Model "
        "Explorer.")


def contenido(m):
    introduccion(m)
    primeros_pasos(m)
    widgets(m)
    modelos(m)
    ejercicios_texto.escribe(m)
    lectura(m)
    problemas(m)
    apendices(m)


def escribe(capturas, salida, trabajo, paginas):
    m = Manual(capturas, trabajo, paginas)
    portada(m)
    m.titulo(1, "Índice", indice=False)
    hueco = m.doc.add_paragraph()._p
    contenido(m)
    m.pon_indice(hueco)
    m.cabecera_y_pie("Foundation Models para Orange · Manual de usuario")
    c = m.doc.core_properties
    c.title, c.author = "Foundation Models para Orange: manual de usuario", "Gualberto Asencio Cortés"
    c.subject, c.language = "orange_gualbe_fund " + VERSION, "es-ES"
    c.comments = c.keywords = ""
    m.doc.save(salida)
    return m.indice


def a_pdf(docx, carpeta):
    with tempfile.TemporaryDirectory() as perfil:
        subprocess.run([SOFFICE, "-env:UserInstallation=file://" + perfil, "--headless",
                        "--convert-to", "pdf", "--outdir", carpeta, docx], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return os.path.join(carpeta, os.path.splitext(os.path.basename(docx))[0] + ".pdf")


def busca_paginas(pdf, indice):
    """En qué página está cada título: las que tienen puntos de relleno son del índice."""
    from pypdf import PdfReader
    textos = ["".join(p.extract_text().split()) for p in PdfReader(pdf).pages]
    i = next(n for n, t in enumerate(textos) if "Índice" in t)
    while textos[i].count("....") > 3 or "Índice" in textos[i][:80]:
        i += 1
    out = {}
    for _, text, _ in indice:
        clave = "".join(text.split())
        i = next(n for n in range(i, len(textos)) if clave in textos[n])
        out[text] = i + 1
    return out, len(textos)


def main():
    capturas, salida = (os.path.abspath(a) for a in sys.argv[1:3])
    docx = os.path.join(salida, NOMBRE + ".docx")
    with tempfile.TemporaryDirectory() as t:
        borrador = os.path.join(t, NOMBRE + ".docx")
        indice = escribe(capturas, borrador, t, {})
        paginas, n = busca_paginas(a_pdf(borrador, t), indice)
        escribe(capturas, docx, t, paginas)
    pdf = a_pdf(docx, salida)
    otra, total = busca_paginas(pdf, indice)
    assert otra == paginas and total == n, "el índice ha movido las páginas"
    print(json.dumps(paginas, ensure_ascii=False, indent=1))
    print("%d páginas, %.1f y %.1f MB" % (total, os.path.getsize(docx) / 1e6,
                                        os.path.getsize(pdf) / 1e6))


if __name__ == "__main__":
    main()
