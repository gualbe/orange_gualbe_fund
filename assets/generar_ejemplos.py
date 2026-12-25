# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.

"""Genera los workflows de ejemplo de Help → Example Workflows.

Uso, con el Python de Orange.app (la Orange más antigua que se use):
    python assets/generar_ejemplos.py [--imagenes CARPETA]

Se montan sin motor ni modelos, en un almacén vacío. ``ejecutar_ejemplos.py`` los hace funcionar
de verdad y contrasta las cifras de las notas.

``--imagenes`` guarda además una captura del lienzo de cada uno (en macOS, con
``QT_QPA_PLATFORM=cocoa`` para que salga con la letra del sistema).

Cada add-on lleva al menos tres ejemplos, de menos a más, que entre todos usan todos sus
widgets. Los datos propios (``generar_datos.py``) van junto a los .ows y se declaran en
``package-data`` (``datos_del_ejemplo``). El formato de ``EJEMPLOS`` está en ``ejemplos_lienzo.genera``.
"""
import os
import sys

import ejemplos_lienzo as lienzo
from ejemplos_lienzo import (abre, datos_de_orange, datos_del_ejemplo, dibuja, genera, temporal,
                             termina)

from orangecontrib.orange_gualbe_fund import api, i18n
from orangecontrib.orange_gualbe_fund.core import files

_VACIO = temporal()
files.default_root = lambda: _VACIO        # sin mirar los modelos que tenga este ordenador
i18n.write_help_pref = lambda lang: None

APRENDE, PRONOSTICA, MIDE = "OWFoundationLearner", "OWFoundationForecaster", "OWFoundationEvaluation"
TABICL = api.ModelRef.of_entry(api.Models(_VACIO).catalog.get("tabiclv2")).to_dict()
CATBOOST = 3                               # cuarto método de Gradient Boosting


def en_es(en, es):
    return en + "\n\n" + es


def hace_falta(modelo, ocupa):
    """La nota de lo que hay que instalar: la misma en todos."""
    return en_es(
        "Needed, only once: the engine (230 MB to download, 0.9 GB on disk) and %s (%s), free to use. "
        "Each widget says what is missing and gets it with one button. Opening this workflow "
        "downloads nothing." % (modelo, ocupa),
        "Hace falta, solo una vez: el motor (230 MB de descarga, 0,9 GB en el disco) y %s (%s), de "
        "uso libre. Cada widget dice qué falta y lo consigue con un botón. Abrir este flujo no "
        "descarga nada." % (modelo, ocupa))


EJEMPLOS = [
    dict(
        fichero="1-explore-models.ows",
        titulo="Foundation Models 1: which models are there for my data?",
        descripcion="Model Explorer shows which foundation models accept a table, how big they are "
                    "and what their licences allow. / Model Explorer enseña qué modelos "
                    "fundacionales admiten una tabla, lo que ocupan y lo que permite su licencia.",
        nodos={
            "datos": ("OWFile", None, (130, 230), datos_de_orange("heart_disease.tab")),
            "explora": ("OWModelExplorer", None, (370, 230), {}),
            "tabla": ("OWTable", "Catalogue", (610, 230), {}),
        },
        enlaces=[("datos", "Data", "explora", "Data"),
                 ("explora", "Catalogue", "tabla", "Data")],
        notas=[(60, 20, 400, 140, en_es(
                    "Open Model Explorer: the cards that are not dimmed are the models that accept "
                    "these data. Green is free to use; orange, only for research.",
                    "Abre Model Explorer: las fichas sin atenuar son los modelos que admiten estos "
                    "datos. En verde, los de uso libre; en naranja, solo para investigar.")),
               (500, 20, 390, 140, en_es(
                    "Nothing is downloaded until you press a button. To try a model with these data, "
                    "choose TabICLv2 and press “Download and use”.",
                    "No se descarga nada hasta que pulsas un botón. Para probar un modelo con estos "
                    "datos, elige TabICLv2 y pulsa «Descargar y usar».")),
               (60, 330, 830, 130, hace_falta("TabICLv2", "225 MB"))]),
    dict(
        fichero="2-table-vs-catboost.ows",
        titulo="Foundation Models 2: a table, against CatBoost",
        descripcion="Foundation Learner predicts house prices without tuning anything, and Test and "
                    "Score compares it with CatBoost. / Foundation Learner predice precios de casas "
                    "sin ajustar nada, y Test and Score lo compara con CatBoost.",
        nodos={
            "datos": ("OWFile", None, (110, 270), datos_de_orange("housing.tab")),
            "fund": (APRENDE, None, (350, 200), {}),
            "cat": ("OWGradientBoosting", "CatBoost", (350, 340), dict(method_index=CATBOOST)),
            "mide": ("OWTestAndScore", None, (620, 270), dict(n_folds=2)),
        },
        enlaces=[("datos", "Data", "fund", "Data"),
                 ("datos", "Data", "mide", "Data"),
                 ("fund", "Learner", "mide", "Learner"),
                 ("cat", "Learner", "mide", "Learner")],
        vacios=["Test and Score"],
        notas=[(40, 20, 420, 130, en_es(
                    "1. Open Foundation Learner. If something is missing, press its button and wait.\n"
                    "2. Open Test and Score and compare the RMSE: the lower, the better.",
                    "1. Abre Foundation Learner. Si falta algo, pulsa su botón y espera.\n"
                    "2. Abre Test and Score y compara el RMSE: cuanto menor, mejor.")),
               (500, 20, 420, 130, en_es(
                    "Measured: TabICLv2, about 2.7; CatBoost, about 3.2. It looks better, but with 506 "
                    "houses that difference may be chance (example 5 shows how to tell).",
                    "Medido: TabICLv2, alrededor de 2,7; CatBoost, de 3,2. Parece mejor, pero con 506 "
                    "casas esa diferencia puede ser azar (el ejemplo 5 enseña a saberlo).")),
               (40, 430, 880, 130, hace_falta("TabICLv2", "225 MB"))]),
    dict(
        fichero="3-forecast.ows",
        titulo="Foundation Models 3: forecasts that say how sure they are",
        descripcion="Foundation Forecaster continues one series (CO2 in the air) and many at once "
                    "(the sales of ten shops), with their intervals. / Foundation Forecaster continúa "
                    "una serie (el CO2 del aire) y muchas a la vez (las ventas de diez tiendas), con "
                    "sus intervalos.",
        nodos={
            "co2": ("OWFile", "CO2 in Mauna Loa", (110, 220), datos_del_ejemplo("co2-mauna-loa.tab")),
            "f1": (PRONOSTICA, "Forecast CO2", (370, 220), dict(horizon=24)),
            "t1": ("OWTable", "Next two years", (630, 220), {}),
            "ventas": ("OWFile", "Shop sales", (110, 370), datos_del_ejemplo("shop-sales.tab")),
            "f2": (PRONOSTICA, "Forecast sales", (370, 370),
                   dict(horizon=14, targets=["sales"], group="shop", covariates=["promotion"])),
            "t2": ("OWTable", "Next two weeks", (630, 370), {}),
        },
        enlaces=[("co2", "Data", "f1", "Time series"), ("f1", "Forecast", "t1", "Data"),
                 ("ventas", "Data", "f2", "Time series"), ("f2", "Forecast", "t2", "Data")],
        vacios=["Next two years", "Next two weeks"],
        notas=[(40, 20, 430, 130, en_es(
                    "Open “Forecast CO2”. The line is the forecast; the light band should hold what "
                    "happens 8 times out of 10.",
                    "Abre «Forecast CO2». La línea es el pronóstico; la banda clara debería contener lo "
                    "que ocurra 8 de cada 10 veces.")),
               (500, 20, 430, 130, en_es(
                    "The orange line is a test: the end of each series is hidden, forecast and compared "
                    "with what happened. Here the mean error is 0.2 ppm; repeating the last year, "
                    "1.9.",
                    "La línea naranja es una prueba: se esconde el final de cada serie, se pronostica y se "
                    "compara con lo que pasó. Aquí el error medio es de 0,2 ppm; repitiendo el último "
                    "año, de 1,9.")),
               (760, 190, 330, 230, en_es(
                    "Below, ten shops at once. The last two weeks have no sales, but their promotions "
                    "are known, and the model uses them. These sales are invented.",
                    "Abajo, diez tiendas a la vez. Las dos últimas semanas no tienen ventas, pero sus "
                    "promociones ya se conocen, y el modelo las usa. Estas ventas son inventadas.")),
               (40, 470, 890, 130, hace_falta("Chronos-3 mini", "93 MB"))]),
    dict(
        fichero="4-few-labels.ows",
        titulo="Foundation Models 4: classify images with only twelve labels",
        descripcion="Foundation Embeddings turns 60 drawings into numbers; with them, a simple model "
                    "learns from three examples of each class. / Foundation Embeddings convierte 60 "
                    "dibujos en números; con ellos, un modelo sencillo aprende de tres ejemplos de "
                    "cada clase.",
        nodos={
            "dibujos": ("OWFoundationEmbeddings", None, (120, 250),
                        dict(folder={"name": "drawings", "key": "", "inside": "drawings"})),
            "elige": ("OWDataSampler", "12 with label", (350, 250),
                      dict(sampling_type=1, sampleSizeNumber=12, stratify=True, use_seed=True)),
            "aprende": ("OWLogisticRegression", None, (570, 190), {}),
            "predice": ("OWPredictions", "The other 48", (790, 250), {}),
        },
        enlaces=[("dibujos", "Embeddings", "elige", "Data"),
                 ("elige", "Data Sample", "aprende", "Data"),
                 ("elige", "Remaining Data", "predice", "Data"),
                 ("aprende", "Model", "predice", "Predictors")],
        vacios=["12 with label", "Logistic Regression", "The other 48"],
        notas=[(40, 20, 430, 130, en_es(
                    "1. Open Foundation Embeddings and get what is missing. The map puts similar drawings "
                    "close together, although nobody told it the classes.",
                    "1. Abre Foundation Embeddings y consigue lo que falte. El mapa junta los dibujos "
                    "parecidos, aunque nadie le ha dicho las clases.")),
               (500, 20, 430, 130, en_es(
                    "2. Open “The other 48”: with 12 labels, it gets 46 of 48 right. They are very "
                    "simple drawings; with real photos, expect less.",
                    "2. Abre «The other 48»: con 12 etiquetas, acierta 46 de 48. Son dibujos muy "
                    "sencillos; con fotos de verdad, espera menos.")),
               (40, 340, 890, 130, hace_falta("DINOv2 small", "88 MB"))]),
    dict(
        fichero="5-tune-and-evaluate.ows",
        titulo="Foundation Models 5: tune a model, keep its versions and check it",
        descripcion="Model Designer and Model Trainer make a version tuned with your data; Model "
                    "Registry keeps it, and Foundation Evaluation says whether it is better. / Model "
                    "Designer y Model Trainer hacen una versión ajustada con tus datos; Model Registry "
                    "la guarda, y Foundation Evaluation dice si es mejor.",
        nodos={
            "datos": ("OWFile", None, (110, 330), datos_de_orange("housing.tab")),
            "base": ("OWModelExplorer", "TabICLv2 (Model Explorer)", (110, 210),
                     dict(chosen_model=TABICL)),
            "disena": ("OWModelDesigner", None, (330, 210), dict(what="tune")),
            "entrena": ("OWModelTrainer", None, (540, 330), {}),
            "registro": ("OWModelRegistry", None, (750, 210), {}),
            "mide": (MIDE, None, (960, 330), {}),
        },
        enlaces=[("base", "Foundation Model", "disena", "Foundation Model"),
                 ("datos", "Data", "disena", "Data"),
                 ("datos", "Data", "entrena", "Data"),
                 ("disena", "Model Design", "entrena", "Model Design"),
                 ("entrena", "Foundation Model", "registro", "Foundation Model"),
                 ("entrena", "Held-out Data", "mide", "Data"),
                 ("base", "Foundation Model", "mide", "Foundation Model"),
                 ("registro", "Foundation Model", "mide", "Foundation Model")],
        vacios=["Model Registry", "Foundation Evaluation"],
        notas=[(40, 20, 480, 130, en_es(
                    "1. Open Model Trainer and press “Train”. One in five houses is set apart: the "
                    "new version never sees them.\n2. Open Foundation Evaluation and press “Evaluate”.",
                    "1. Abre Model Trainer y pulsa «Entrenar». Una de cada cinco casas se aparta: la "
                    "versión nueva nunca las ve.\n2. Abre Foundation Evaluation y pulsa «Evaluar».")),
               (560, 20, 480, 130, en_es(
                    "Is it worth it? When we tried it, the error went from 2.46 to 2.29, but the "
                    "difference may be chance: do not count on tuning always improving things.",
                    "¿Merece la pena? Cuando lo probamos, el error pasó de 2,46 a 2,29, pero la diferencia "
                    "puede ser azar: no des por hecho que ajustar siempre mejora.")),
               (40, 430, 480, 130, en_es(
                    "Model Registry keeps every version, with its data, its recipe and its scores. If "
                    "one turns out worse, go back to the previous one.",
                    "Model Registry guarda cada versión, con sus datos, su receta y sus cifras. Si una "
                    "sale peor, vuelve a la anterior.")),
               (560, 430, 480, 180, hace_falta("TabICLv2", "225 MB"))]),
]


def main():
    imagenes = sys.argv[sys.argv.index("--imagenes") + 1] if "--imagenes" in sys.argv else None
    for ejemplo in EJEMPLOS:
        ruta = genera(ejemplo)
        print(os.path.basename(ruta), os.path.getsize(ruta), "bytes")
        if imagenes:
            esquema, _, segundos = abre(ruta)
            dibuja(esquema, os.path.join(imagenes, ejemplo["fichero"][:-4] + ".png"))
            print(f"  abierto en {segundos:.1f} s")
    termina()


if __name__ == "__main__":
    main()
