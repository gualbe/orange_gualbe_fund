# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Capítulo 5: los ejercicios. Las cifras son las que imprime ejercicios.py al ejecutarlos."""


def escribe(m):
    m.h1("5. Ejercicios paso a paso")
    m.p("Los diez ejercicios van de menos a más. Los seis primeros usan modelos tal como se descargan; "
        "del séptimo al décimo, los ajustas, los diseñas y los gestionas. Los datos vienen con Orange "
        "o con este add-on, y solo hacen falta modelos de uso libre. Si prefieres empezar por un "
        "workflow ya montado, mira el apartado 2.6.")
    m.tabla(["N.º", "Ejercicio", "Aprenderás a…"], [
        ["1", "Elegir un modelo y probarlo", "Encontrar un modelo para tus datos y ver si compensa"],
        ["2", "Una tabla, frente a CatBoost", "Usar el modelo como cualquier otro de Orange"],
        ["3", "Evaluar sin hacerte trampas", "Saber si una diferencia es real o azar"],
        ["4", "Pronosticar una serie", "Leer un pronóstico y su intervalo"],
        ["5", "Diez tiendas y sus promociones", "Pronosticar muchas series con lo que ya sabes"],
        ["6", "Imágenes con doce etiquetas", "Clasificar imágenes casi sin ejemplos"],
        ["7", "Ajustar un modelo con tus datos", "Entrenar, y medir sin engañarte"],
        ["8", "Diseñar un modelo desde cero", "Montar y entrenar una red propia"],
        ["9", "Versiones: comparar y volver atrás", "Llevar el control de tus modelos"],
        ["10", "Exportar e importar", "Llevar un modelo a otro ordenador"]], [1.1, 6.5, 9.0])
    m.recuadro("nota", "Las pantallas y las cifras son reales, obtenidas con la versión 0.1.0 en un Mac "
               "con Apple M4 Max. Con los mismos datos y ajustes, los aciertos y los errores deberían "
               "salirte iguales o casi. Los tiempos dependen del ordenador: en uno modesto pueden ser "
               "varias veces mayores.")
    m.recuadro("consejo", "Los datos propios de los ejercicios 4, 5, 6 y 8 van con los workflows de "
               "ejemplo. Lo más cómodo es abrir el ejemplo que se indica (**Help → Example "
               "Workflows**) y seguir desde ahí.")

    # - 1 -
    m.ficha(1, "Elegir un modelo y probarlo", "Inicial", "10 min",
            "heart_disease (303 pacientes, 13 atributos)")
    m.recuadro("objetivo", "Encontrar los modelos que admiten una tabla, descargar uno y comprobar si "
               "acierta más que algo sencillo.")
    m.figura("wf1", "Workflow del ejercicio 1.", 6.5, borde=False)
    m.pasos("Añade un **File**, pulsa **Browse documentation datasets** y elige `heart_disease.tab`.",
            "Añade **Model Explorer** y conéctalo a File. Las fichas de los modelos que no sirven para "
            "una tabla se atenúan: quedan cuatro.",
            "Pulsa la ficha de **TabICLv2**, la única en verde de esas cuatro. A la derecha se ve lo que "
            "descarga.",
            "Pulsa «Descargar y usar» y espera. La primera vez se instala también el motor.",
            "Pulsa «Probar con mis datos».")
    m.figura("cap2_explorer", "Antes de descargar: los modelos que admiten los datos y lo que falta.",
             marcas=("caja:Tus datos", "cards", "box", "go_button"))
    m.figura("ej1_prueba", "El resultado de la prueba.", 7, recorte=("details", "trial_note"))
    m.recuadro("observa", [
        "TabICLv2 acierta el **83,8 %** y una regresión logística, el **84,8 %**. El widget lo dice sin "
        "rodeos: no mejora a las referencias sencillas con estos datos.",
        "No es un fallo. Son 303 filas de un problema en el que casi cualquier método llega al mismo "
        "sitio.",
        "Decir siempre la clase más frecuente ya acierta el 54,1 %. Sin esa cifra al lado, un 83,8 % "
        "parecería mejor de lo que es."])
    m.recuadro("consejo", "Más abajo, en el mismo panel, están las capas del modelo. TabICLv2 dedica el "
               "93 % de los parámetros de su clasificador a comparar unas filas con otras.")
    m.recuadro("reto", "Cambia el conjunto por `housing.tab` y vuelve a pulsar «Probar con mis datos». "
               "¿Compensa ahora?")
    m.recuadro("solucion", "Sí parece: con *housing*, el error (RMSE) de TabICLv2 es de 2,91 y el de una "
               "regresión lineal, de 4,89. El ejercicio 2 lo enfrenta a un rival más serio.")

    # - 2 -
    m.ficha(2, "Una tabla, frente a CatBoost", "Inicial", "10 min",
            "housing (506 zonas de Boston, 13 atributos; se predice un valor)")
    m.recuadro("objetivo", "Usar un modelo fundacional en Test and Score, como cualquier otro algoritmo "
               "de Orange, y compararlo con uno de los mejores métodos clásicos.")
    m.figura("wf2", "Workflow del ejercicio 2. Es el ejemplo 2 del add-on.", 11, borde=False)
    m.pasos("Carga `housing.tab` en un **File** y conéctalo a **Foundation Learner**.",
            "Ábrelo. Si falta algo, pulsa el botón que lo consigue.",
            "Añade **Gradient Boosting** y elige en él *Gradient Boosting (catboost)*.",
            "Conecta File, Foundation Learner y Gradient Boosting a **Test and Score**, con 5 "
            "particiones.",
            "Compara la columna **RMSE**: el error típico, en miles de dólares. Cuanto menor, mejor.")
    m.figura("ej2_fl", "Foundation Learner prueba el modelo por su cuenta, con cada casa predicha sin "
             "haberla visto.", 9.5, recorte=("note", "views"))
    m.figura("ej2_ts", "Test and Score, con los dos.", 13)
    m.recuadro("observa", [
        "TabICLv2 se equivoca en **2,69** y CatBoost, en **3,20**. No has ajustado nada: el modelo lee "
        "las filas conocidas y contesta.",
        "En el gráfico, los puntos se ciñen a la diagonal menos en la columna de la derecha: los "
        "precios de estos datos están recortados en 50.",
        "La columna *Train* de TabICLv2 marca 0. No es que no trabaje: lo hace todo al predecir."])
    m.recuadro("reto", "Pon un **Data Sampler** detrás de File, con *Fixed sample size* de 60 filas, y "
               "repite la comparación. ¿Qué pasa con tan pocas casas?")
    m.recuadro("solucion", "La diferencia se dispara: 2,94 frente a 4,94. Pero no celebres todavía. Con "
               "60 filas, unas pocas casas raras deciden el resultado; en el ejercicio 3 lo medirás "
               "bien.")

    # - 3 -
    m.ficha(3, "Evaluar sin hacerte trampas", "Intermedio", "15 min", "heart_disease y housing")
    m.recuadro("objetivo", "Medir un modelo con varios repartos de los datos y saber si su ventaja se "
               "distingue del azar.")
    m.figura("wf3", "Workflow del ejercicio 3.", 7, borde=False)
    m.pasos("Conecta `heart_disease.tab` a **Foundation Evaluation** y ábrelo. No empieza solo: dice "
            "cuánto tardará.",
            "Pulsa «Evaluar».",
            "Lee primero la frase de arriba y después la tabla «Mejora en AUC».",
            "Abre la pestaña «Gráfico».",
            "En «Evaluaciones guardadas», pulsa «Guardar esta evaluación en el modelo» y después "
            "«Repetir la última guardada».")
    m.figura("ej3_resultado", "La frase del resultado, en naranja: la diferencia puede deberse al azar.")
    m.tabla(["", "TabICLv2", "Mejor referencia", "Mejora (intervalo del 95 %)", "p"], [
        ["heart_disease, AUC", "0,911", "0,910 (reg. logística)", "+0,001 (−0,014 a +0,015)", "0,94"],
        ["housing, RMSE", "2,72", "3,09 (CatBoost)", "+0,37 (−0,41 a +1,14)", "0,31"],
        ["housing, 60 casas, RMSE", "2,82", "3,16 (CatBoost)", "+0,34 (−0,71 a +1,39)", "0,48"]],
        [4.0, 2.2, 3.9, 4.8, 1.7], 9)
    m.recuadro("observa", [
        "**Ninguna de las tres ventajas está demostrada**: los tres intervalos incluyen el cero. "
        "“No demostrada” no quiere decir que sean iguales, sino que estos datos no bastan para saberlo.",
        "Con 60 casas, la paliza del ejercicio 2 (2,94 frente a 4,94) se queda en 2,82 frente a 3,16 al "
        "repartir los datos de diez maneras. Aquella era, en buena parte, la suerte de un reparto.",
        "Al repetir la evaluación guardada sale lo mismo. Así puedes comprobar dentro de un año, o en "
        "otro ordenador con los mismos datos, una cifra que hayas publicado."])
    m.figura("ej3_grafico", "¿Acierta tanto como dice? Cerca de la línea de trazos, sí.", 12.5,
             recorte=("chart_combo", "legend", "chart"))
    m.recuadro("atencion", "La trampa más frecuente no se ve en ninguna cifra: que varias filas sean del "
               "mismo paciente, tienda o máquina. Si unas caen en la parte de aprender y otras en la de "
               "medir, el modelo reconoce al paciente en vez de aprender. Elige esa columna en «Sin "
               "separar».")
    m.recuadro("reto", "Repite la medida de `housing.tab` con otra «Semilla». ¿Cambia la conclusión?")
    m.recuadro("solucion", "Cambiarán un poco las cifras, porque los repartos son otros. Si la conclusión "
               "cambiara con la semilla, sería señal de que no hay datos bastantes para concluir. Lo que "
               "no vale es probar semillas y quedarse con la que más gusta.")

    # - 4 -
    m.ficha(4, "Pronosticar una serie", "Inicial", "10 min",
            "co2-mauna-loa: CO₂ del aire, por meses, de 1958 a 2001 (ejemplo 3 del add-on)")
    m.recuadro("objetivo", "Pronosticar los dos años siguientes y comprobar, con el final de la serie "
               "escondido, cuánto fiarse.")
    m.figura("wf4", "Workflow del ejercicio 4.", 10.5, borde=False)
    m.pasos("Abre el ejemplo **Foundation Models 3** y el widget «Forecast CO2».",
            "Si falta algo, pulsa el botón que lo consigue: el modelo es Chronos-3 mini, de 93 MB.",
            "Mira el gráfico. Amplía el final con la rueda del ratón.",
            "Lee la tabla de debajo.",
            "Abre «Next two years»: cada mes tiene su pronóstico y los extremos de su intervalo.")
    m.figura("ej4_cerca", "Los últimos años conocidos. En naranja, la prueba con el final escondido; en "
             "azul, el pronóstico.", 14, marcas=("horizon_spin", "level_combo", "test_check", "chart",
                                                "note"))
    m.recuadro("observa", [
        "El modelo nunca se ha entrenado con tu serie, pero continúa tanto la subida como el vaivén de "
        "cada año.",
        "En la prueba se equivoca en **0,20 ppm** de media. Repetir el último año se equivoca en 1,88, y "
        "repetir el último valor, en 2,42.",
        "El *error relativo (MASE)* es **0,18**: mucho menos que lo que cambia el CO₂ de un mes al "
        "siguiente.",
        "La banda se ensancha con el tiempo. Para diciembre de 2003 va de 371,8 a 376,1."])
    m.recuadro("atencion", "El intervalo del 80 % contuvo el 100 % de los valores escondidos. No quiere "
               "decir que sea perfecto: son 24 meses de una sola serie. Y esta serie es famosa y "
               "pública: el modelo puede haberla visto. Compruébalo siempre con datos tuyos.")
    m.recuadro("reto", "Pon 120 en «Pasos por delante»: diez años. ¿Sigue mereciendo la pena?")
    m.recuadro("solucion", "Sí, aunque con menos precisión: se equivoca en 1,08 ppm, frente a 7,89 al "
               "repetir el último ciclo. El intervalo contiene el 91 % de los valores escondidos.")

    # - 5 -
    m.ficha(5, "Diez tiendas y sus promociones", "Intermedio", "15 min",
            "shop-sales: un año de ventas inventadas de diez tiendas (ejemplo 3 del add-on)")
    m.recuadro("objetivo", "Pronosticar muchas series a la vez, aprovechar algo que ya se sabe del futuro "
               "y medir si el modelo mejora a los métodos de siempre.")
    m.figura("wf5", "Workflow del ejercicio 5.", 8.5, borde=False)
    m.pasos("En el mismo ejemplo, abre «Forecast sales». *Una serie por cada* tienda ya está elegido.",
            "Fíjate en «Covariables»: *promotion* está marcada. La tabla termina con 14 días sin ventas, "
            "pero con sus promociones ya decididas.",
            "Recorre las tiendas con la lista «Serie».",
            "Quita la marca de *promotion* y compara el error.",
            "Conecta el mismo File a **Foundation Evaluation**, pon 14 en «Pasos por delante» y 5 en "
            "«Orígenes», y pulsa «Evaluar».")
    m.figura("ej5_con", "La primera tienda, con sus promociones: los picos del pronóstico.", 13.5,
             marcas=("group_combo", "covariate_list", "series_combo"))
    m.tabla(["Error relativo (MASE) en los últimos 14 días", "Valor"], [
        ["Chronos-3 mini, con promociones", "**0,79**"],
        ["Chronos-3 mini, sin promociones", "0,83"], ["Repetir el último ciclo", "1,22"],
        ["Repetir el último valor", "1,41"]], [10, 3])
    m.p("El último ciclo es la última semana, salvo en la tienda 7: su ciclo no se ve con claridad, y ahí "
        "se repite el último valor.")
    m.figura("ej5_evaluacion", "Medido con cinco cortes por tienda, sin promociones: en verde, una mejora "
             "demostrada.", 14.5)
    m.recuadro("observa", [
        "**Esta mejora sí se distingue del azar**: 0,65 frente a 0,85 del suavizado exponencial, con un "
        "intervalo de +0,06 a +0,34 y p = 0,011.",
        "Las promociones ayudan, aunque poco: el modelo ya reconoce en el pasado qué días se vende más.",
        "Hay diez series y no una. Por eso aquí se puede concluir y en el ejercicio 4 no."])
    m.recuadro("consejo", "Una covariable solo ayuda hacia delante si conoces su futuro: precios, festivos "
               "o promociones, sí; la temperatura de dentro de dos semanas, no. Déjala en la tabla con el "
               "objetivo vacío, o dala en *Future covariates*.")
    m.recuadro("reto", "¿Qué pasa si eliges «(ninguna)» en *Una serie por cada*?")
    m.recuadro("solucion", "Las fechas se repiten diez veces, una por tienda, y todas las tiendas pasarían "
               "por una sola serie. El widget avisa de las filas que repiten un momento.")

    # - 6 -
    m.ficha(6, "Imágenes con doce etiquetas", "Inicial", "10 min",
            "drawings: 60 dibujos de tazas, peces, casas y árboles (ejemplo 4 del add-on)")
    m.recuadro("objetivo", "Clasificar imágenes con solo tres ejemplos de cada clase, gracias a un modelo "
               "que ya sabe mirar.")
    m.figura("wf6", "Workflow del ejercicio 6.", 13, borde=False)
    m.pasos("Abre el ejemplo **Foundation Models 4** y el widget **Foundation Embeddings**.",
            "Si falta algo, pulsa el botón: el modelo es DINOv2 small, de 88 MB.",
            "Mira el mapa. Amplía con la rueda y arrastra para seleccionar.",
            "Abre «12 with label»: **Data Sampler** se queda con 12 dibujos, tres de cada clase. Son los "
            "únicos con los que aprende la regresión logística.",
            "Abre «The other 48» (**Predictions**) y mira la columna *CA*, el acierto.")
    m.figura("ej6_mapa", "El mapa de los 60 dibujos. El modelo no conoce las clases: el color se pone "
             "después.", 13, marcas=("folder_button", "method_combo", "color_combo", "map", "note"))
    m.figura("ej6_pred", "Las predicciones de los 48 dibujos que no tenían etiqueta.", 13.5)
    m.recuadro("observa", [
        "Con doce etiquetas acierta **46 de 48** (el 95,8 %).",
        "Cada dibujo se ha convertido en 384 números. La imagen más parecida a cada una es siempre de su "
        "misma clase; al azar lo sería en el 24 % de los casos.",
        "El mapa solo conserva el 31 % de las diferencias. Dos dibujos cercanos pueden no parecerse "
        "tanto: fíate del porcentaje de vecinos."])
    m.recuadro("atencion", "Son dibujos muy sencillos. Con fotos de verdad, o con clases que se distinguen "
               "por un detalle, harán falta más etiquetas y acertará menos.")
    m.recuadro("reto", "¿Y con una sola etiqueta por clase? ¿Y con seis? Cambia el tamaño de la muestra "
               "en Data Sampler.")
    m.recuadro("solucion", "Con 4 etiquetas en total acierta 48 de 56 (el 86 %), y con 24, los 36 que "
               "quedan. Las primeras etiquetas son las que más valen.")

    # - 7 -
    m.ficha(7, "Ajustar un modelo con tus datos", "Avanzado", "20 min",
            "housing (ejemplo 5 del add-on)")
    m.recuadro("objetivo", "Crear una versión de TabICLv2 ajustada a tus datos, medirla con filas que no "
               "ha visto y ver qué pasa si se mide mal.")
    m.figura("wf7", "Workflow del ejercicio 7.", 12, borde=False)
    m.pasos("Conecta `housing.tab` a **Model Trainer**. Deja «Pequeños ajustes (LoRA)» y TabICLv2.",
            "Mira «Apartar»: el 20 % de las casas se guarda y solo se usará al final.",
            "Pulsa «Entrenar» y observa la curva de validación.",
            "Lee la pestaña «Resultado».",
            "Conecta *Held-out Data* y *Foundation Model* a **Foundation Evaluation**. Añade también "
            "TabICLv2, desde Model Explorer, y pulsa «Evaluar».")
    m.figura("reparto", "Cómo se reparten las 506 casas.", 12.5, borde=False)
    m.figura("ej7_curva", "La curva azul es la que importa. En verde, el mejor momento: el paso 40 de "
             "100.", 13.5, marcas=("caja:Qué se entrena", "caja:Los datos", "caja:Cómo aprende",
                                   "go_button", "chart"))
    m.figura("ej7_resultado", "El resultado, con las 102 casas apartadas.", 13.5,
             recorte=("tabs", "verdict", "result_note", "remarks"), margen=0)
    m.recuadro("observa", [
        "El error baja de **2,46 a 2,29**. Parece una mejora, pero **puede ser casualidad** (p = 0,35).",
        "Frente a CatBoost (2,75) la mejora sí se distingue del azar (p = 0,025). Ahora bien, sin "
        "ajustar el modelo ya iba por delante.",
        "Aprender ha durado 13 segundos. A los pocos pasos la validación dejó de mejorar y el "
        "entrenamiento paró solo."])
    m.p("Con Foundation Evaluation las cifras son otras: 3,10 la versión ajustada, 3,24 TabICLv2 y 3,89 "
        "CatBoost. Es normal. Allí los modelos aprenden solo de las 102 casas apartadas, repartidas en "
        "cinco partes, y no de las 404 del principio. El orden es el mismo, y la conclusión también: no "
        "se puede asegurar que ajustar haya servido.")
    m.h3("La trampa")
    m.pasos("Conecta ahora el **File**, con todas las casas, a otro Foundation Evaluation, y a él la "
            "versión ajustada. Pulsa «Evaluar».")
    m.figura("ej7_mal", "Medida con filas que ya ha visto: el widget no deja concluir nada.", 14,
             recorte=("result_note",), margen=4)
    m.recuadro("atencion", "Aquí la versión ajustada sale con 2,57, mejor que cualquier referencia, pero "
               "**aprendió de 404 de esas 506 casas**. Es como examinar a alguien con las preguntas que "
               "ya le diste resueltas. El widget lo detecta, no lo cuenta como mejora y no deja guardar "
               "la evaluación. En Test and Score, la versión se niega a predecir esas filas.")
    m.recuadro("reto", "Repite el ajuste con «Solo la salida». ¿Va mejor?")
    m.recuadro("solucion", "No: el error es 2,44, casi el de partida (2,46). Es más rápido, 6 segundos, "
               "pero aquí apenas cambia nada. Esa versión te servirá en el ejercicio 9.")

    # - 8 -
    m.ficha(8, "Diseñar un modelo desde cero", "Avanzado", "15 min", "drawings y heart_disease")
    m.recuadro("objetivo", "Montar una red propia, entrenarla y ver a qué distancia queda de un modelo "
               "que ha visto millones de imágenes.")
    m.figura("wf8", "Workflow del ejercicio 8.", 11.5, borde=False)
    m.pasos("Parte del Foundation Embeddings del ejercicio 6 y conéctalo a **Model Designer**.",
            "En «Plantilla», elige «Imágenes · Red convolucional».",
            "Lee el diagrama de arriba abajo. Cambia el «Lado de la imagen» y mira cómo cambian la "
            "memoria y el tiempo; después déjalo en 64 px.",
            "Conecta **Model Trainer** a Foundation Embeddings (*Data*) y a Model Designer (*Model "
            "Design*), y pulsa «Entrenar».")
    m.figura("ej8_diseno", "El diseño: 343.808 parámetros en cuatro etapas.", 11.5,
             marcas=("kind_combo", "size_box", "diagram", "numbers_note"))
    m.figura("ej8_curva", "La red aprende los dibujos que ve (gris) mucho mejor que los que no ve (azul).",
             13, recorte=("chart",), margen=6)
    m.tabla(["Con los 12 dibujos apartados", "Acierto", "AUC"], [
        ["DINOv2 small, ya entrenado", "**100 %**", "**1,000**"],
        ["Tu red, desde cero", "58,3 %", "0,870"],
        ["Regresión logística sobre píxeles", "41,7 %", "0,667"],
        ["Siempre la misma clase", "25,0 %", "0,500"]], [8, 3, 3])
    m.recuadro("observa", [
        "Tu red ha aprendido algo con solo 41 dibujos y en 3 segundos, pero queda lejos de DINOv2, que "
        "aprendió de 142 millones de imágenes.",
        "Con 12 dibujos para medir, ni siquiera la ventaja de DINOv2 llega a p < 0,05 (es 0,08). Un "
        "examen tan corto dice poco."])
    m.h3("Para ir más allá: tu propio modelo fundacional de tablas")
    m.pasos("Conecta `heart_disease.tab` a Model Designer y a Model Trainer, y elige la plantilla «Tablas "
            "· Transformer de tablas», en tamaño mini.",
            "Entrénalo. Son 1.500 pasos: aquí ha tardado unos 3 minutos con la tarjeta gráfica y ha usado 3,8 GB de "
            "memoria.")
    m.figura("ej8_tabla", "El modelo de tablas: 836.722 parámetros.", 10.5)
    m.recuadro("observa", [
        "Este modelo **no aprende de tus pacientes**. Aprende a leer tablas a partir de tablas "
        "inventadas, igual que TabICLv2, y al final predice las tuyas sin volver a entrenar.",
        "En los 61 pacientes apartados consigue un AUC de **0,905**, frente a 0,910 de TabICLv2 y 0,904 "
        "de una regresión logística: no se distinguen. Es 67 veces más pequeño que TabICLv2.",
        "No lo tomes por un sustituto: el ejercicio 1 ya enseñó que con estos datos casi todo empata."])
    m.recuadro("reto", "¿Cuándo tendría sentido entrenar una red propia de imágenes en tu trabajo?")
    m.recuadro("solucion", "Cuando tus imágenes no se parecen en nada a fotos corrientes (espectros, "
               "microscopía, radar) y tienes miles con su etiqueta. Aun así, prueba antes un modelo "
               "descargado y uno ajustado.")

    # - 9 -
    m.ficha(9, "Versiones: comparar y volver atrás", "Avanzado", "15 min",
            "housing, con las dos versiones del ejercicio 7")
    m.recuadro("objetivo", "Tener dos versiones de un modelo, validarlas, poner una en uso y poder volver "
               "a la otra.")
    m.figura("wf9", "Workflow del ejercicio 9. Trainer A y Trainer B son dos Model Trainer.", 13.5,
             borde=False)
    m.pasos("Entrena una versión con «Pequeños ajustes (LoRA)» y otra con «Solo la salida», con la misma "
            "semilla y el mismo «Apartar»: así las dos apartan las mismas casas.",
            "Mide las dos en **Foundation Evaluation** con *Held-out Data*.",
            "En «Evaluaciones guardadas», elige cada versión, pulsa «Guardar esta evaluación en el "
            "modelo» y después «Marcar como validada».",
            "Abre **Model Registry**. Elige la versión 1 y pulsa «Activar»; haz lo mismo con la 2.",
            "Pulsa «Volver a la anterior»: la versión 1 vuelve a estar activa.",
            "Abre la pestaña «Comparar» y elige la otra versión.")
    m.figura("ej9_vuelta", "El árbol de versiones. Cada una cuelga del modelo del que sale.", 14.5,
             marcas=("caja:Esta versión", "tree", "tabs"))
    m.figura("ej9_comparar", "Solo lo que cambia entre las dos.", 12.5,
             recorte=("other", "different_check", "compared"), margen=6, partida=True)
    m.recuadro("observa", [
        "Ajuste, tamaño (1,4 y 6,2 MB) y ritmo de aprendizaje son lo único distinto; el widget oculta "
        "los 30 datos iguales.",
        "Las cifras se ponen juntas porque se midieron con los mismos datos y cortes: 2,29 y 2,44 al "
        "entrenar, 3,10 y 3,22 en Foundation Evaluation. Si no, el widget lo diría.",
        "Una versión ajustada solo guarda lo que cambia. Por eso ocupa 1,4 MB y no 225, y por eso no se "
        "puede borrar TabICLv2 mientras existan."])
    m.recuadro("consejo", "Escribe en «Tus notas» por qué hiciste cada versión. Dentro de tres meses será "
               "lo único que no recuerdes.")
    m.recuadro("reto", "Intenta validar una versión recién entrenada, sin evaluarla antes. ¿Qué dice el "
               "widget?")
    m.recuadro("solucion", "Que antes hay que evaluarla en este ordenador con Foundation Evaluation. La "
               "medida que hace Model Trainer se guarda y se ve en la ficha.")

    # - 10 -
    m.ficha(10, "Exportar e importar", "Intermedio", "10 min", "La versión 1 del ejercicio 9")
    m.recuadro("objetivo", "Guardar una versión en un fichero y usarla en otro ordenador.")
    m.pasos("En **Model Registry**, elige la versión 1 y pulsa «Exportar…».",
            "Deja marcada la casilla que incluye su modelo base y elige dónde guardarla. El fichero "
            "termina en `.fundmodel` y ocupa **226 MB**; sin la base serían poco más de 1.",
            "En el otro ordenador, instala el add-on y el motor, y pulsa «Importar un modelo…».",
            "Lee la ficha de la versión importada.")
    m.figura("ej10_importado", "La versión, importada en un almacén distinto: vuelve a ser un borrador.",
             recorte=("caja:Esta versión", "caja:Desde un fichero", "tree", (12, 466, 568, 224)),
             marcas=("caja:Esta versión", "caja:Desde un fichero", "tree"), margen=10)
    m.recuadro("observa", [
        "Llegan los pesos, cómo se hizo y sus evaluaciones. **No llegan tus datos.**",
        "Las evaluaciones llevan el rótulo «Importada, sin medir aquí» y no bastan para validarla: hay "
        "que medirla en ese ordenador.",
        "La versión recuerda de forma aproximada qué filas ha visto, pero con menos detalle que en el "
        "ordenador donde se entrenó."])
    m.recuadro("atencion", "Exportar no te da permiso para repartir el modelo. Si la licencia lo prohíbe, "
               "el widget avisa antes: el fichero es para tu propio uso. TabICLv2 es de uso libre.")
    m.recuadro("reto", "El otro ordenador ya tiene TabICLv2. ¿Cómo harías el fichero más pequeño?")
    m.recuadro("solucion", "Quita la marca de «Incluir su modelo base» al exportar. Quien lo importe "
               "necesitará tener ya TabICLv2.")
