# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Los textos de la interfaz en español. ``i18n.py`` los junta con los del núcleo."""
ES = {
    # - comunes -
    "Saved options not recognised, set to their default value: {}":
        "Opciones guardadas que no se reconocen, puestas a su valor por defecto: {}",
    "Tables": "Tablas",
    "Time series": "Series temporales",
    "Images": "Imágenes",
    "Classification": "Clasificación",
    "Regression": "Regresión",
    "Forecasting": "Pronóstico",
    "Representation": "Representación",
    "Classification by name": "Clasificación por nombre",
    "Research only": "Solo investigación",
    "research only": "solo investigación",
    "Free to use": "Uso libre",
    " mil M": " mil M",
    "{} parameters": "{} parámetros",
    "{} parameters · {} · {}": "{} parámetros · {} · {}",
    "Yes": "Sí",
    "Cancel": "Cancelar",
    "Delete": "Borrar",
    "Stop": "Parar",
    "Any": "Cualquiera",
    "Model": "Modelo",
    "Data": "Datos",
    "Licence": "Licencia",
    "Size": "Tamaño",
    "Page": "Página",
    "There is no free space left on the disk.": "No queda espacio libre en el disco.",
    "The disk gave an error: {}": "El disco ha dado un error: {}",
    # - preparar -
    "It needs about {} GB of memory, and this computer has {}.":
        "Necesita unos {} GB de memoria, y este ordenador tiene {}.",
    "It takes {} MB, and there are {} MB free.": "Ocupa {} MB, y hay {} MB libres.",
    "Downloading the model": "Descargando el modelo",
    "{} is not on this computer and is not in the catalogue. Import it, or choose another model.":
        "{} no está en este ordenador ni en el catálogo. Impórtalo o elige otro modelo.",
    "This add-on cannot use {} yet.": "Este add-on todavía no sabe usar {}.",
    "The authors of {} ask you to request access on its page, and this add-on cannot do that.":
        "Los autores de {} piden solicitar acceso en su página, y este add-on no puede hacerlo.",
    "The engine for {} is not available on this system.":
        "El motor para {} no está disponible en este sistema.",
    "Pause": "Pausa",
    "Resume": "Reanudar",
    "Starting…": "Empezando…",
    "Repair the engine": "Reparar el motor",
    "Install the engine": "Instalar el motor",
    "Install and download": "Instalar y descargar",
    "Download the model": "Descargar el modelo",
    "Download and use": "Descargar y usar",
    "about {}": "unos {}",
    "Asking for its description…": "Pidiendo su ficha…",
    "If you accept them, it downloads {}.": "Si las aceptas, descarga {}.",
    "{} is not on this computer. The list does not say how much it downloads: you will see it "
    "before it starts.":
        "{} no está en este ordenador. La lista no dice cuánto descarga: lo verás antes de empezar.",
    "The list did not say its size. If you agree, press the button again.":
        "La lista no decía su tamaño. Si te parece bien, vuelve a pulsar el botón.",
    "It is bigger than the list said ({}). If you agree, press the button again.":
        "Es más grande de lo que decía la lista ({}). Si te parece bien, vuelve a pulsar el botón.",
    "Install and sign in…": "Instalar e iniciar sesión…",
    "Sign in and download…": "Iniciar sesión y descargar…",
    "The engine is damaged. Repairing it downloads only what is wrong.":
        "El motor está dañado. Al repararlo se descarga solo lo que está mal.",
    "The engine is missing: the libraries that run the models, apart from Orange. It downloads {} "
    "and takes {}.":
        "Falta el motor: las bibliotecas que hacen funcionar los modelos, aparte de Orange. "
        "Descarga {} y ocupa {}.",
    "{} is not on this computer: it downloads {}.": "{} no está en este ordenador: descarga {}.",
    "Your browser will open the website of its authors: sign in there and accept the licence.":
        "Se abrirá en tu navegador la web de sus autores: inicia sesión allí y acepta la licencia.",
    "It has terms of use: you will see them before downloading.":
        "Tiene condiciones de uso: las verás antes de descargar.",
    "Free space: {}.": "Espacio libre: {}.",
    "There is not enough free space: {} are needed and there are {}.":
        "No hay espacio libre suficiente: hacen falta {} y hay {}.",
    "{} of {}": "{} de {}",
    "less than a minute left": "queda menos de un minuto",
    "about {} min left": "quedan unos {} min",
    "Installed. It takes {}.": "Instalado. Ocupa {}.",
    "Check and repair": "Comprobar y reparar",
    "Delete…": "Borrar…",
    "Checking the engine…": "Comprobando el motor…",
    "The engine is fine.": "El motor está bien.",
    "Repaired: {} packages.": "Reparado: {} paquetes.",
    "Deleting the engine…": "Borrando el motor…",
    "Delete the engine": "Borrar el motor",
    "The engine is deleted from this computer, for this version of Python. The models stay, but "
    "they cannot be used until you install it again.":
        "El motor se borra de este ordenador, para esta versión de Python. Los modelos se quedan, "
        "pero no se podrán usar hasta que vuelvas a instalarlo.",
    # - condiciones de uso -
    "Terms of use of {}": "Condiciones de uso de {}",
    "Its licence is not one of the usual free ones: read it before using the model.":
        "Su licencia no es una de las libres habituales: léela antes de usar el modelo.",
    "Read the whole text: {}": "Leer el texto completo: {}",
    "Its authors also ask you to sign in on their website and accept the licence there. Their own "
    "library opens your browser; this add-on neither sees nor keeps your password.":
        "Sus autores piden además iniciar sesión en su web y aceptar allí la licencia. Su propia "
        "biblioteca abre tu navegador; este add-on ni ve ni guarda tu contraseña.",
    "I accept these terms": "Acepto estas condiciones",
    "The workflow was saved with another revision of this model.":
        "El flujo se guardó con otra revisión de este modelo.",
    # - Foundation Learner -
    "Options": "Opciones",
    "Name": "Nombre",
    "Name:": "Nombre:",
    "Run on:": "Calcular en:",
    "The fastest": "Lo más rápido",
    "Graphics card": "Tarjeta gráfica",
    "Processor": "Procesador",
    "Images:": "Imágenes:",
    "Try it with these data": "Probarlo con estos datos",
    "Predict each row without having seen it": "Predecir cada fila sin haberla visto",
    "Up to {} rows, at random": "Hasta {} filas, al azar",
    "All the rows": "Todas las filas",
    "Compute": "Calcular",
    "Predicted": "Predicho",
    "Real": "Real",
    "Real: {}": "Real: {}",
    "{} rows of {} predicted as {} ({})": "{} filas de {} predichas como {} ({})",
    "The model is not ready yet: see the panel on the left.":
        "El modelo todavía no está listo: mira el panel de la izquierda.",
    "Connect data to try the model here, or connect this widget to Test & Score.":
        "Conecta datos para probar aquí el modelo, o conecta este widget a Test & Score.",
    "Test & Score does not accept a table with only images: pass it through Foundation Embeddings "
    "first.": "Test & Score no admite una tabla que solo lleve imágenes: pásala antes por Foundation "
              "Embeddings.",
    # - Foundation Forecaster -
    "Series": "Series",
    "Columns to forecast": "Columnas que pronosticar",
    "Covariates": "Covariables",
    "Columns that help to forecast. If the future ones are known, give them in Future covariates.":
        "Columnas que ayudan a pronosticar. Si se conocen sus valores futuros, dalos en Future "
        "covariates.",
    "One series for each:": "Una serie por cada:",
    "(only one)": "(solo una)",
    "Time: {}": "Tiempo: {}",
    "Without a column of time: one step per row.": "Sin columna de tiempo: un paso por fila.",
    "Steps ahead:": "Pasos por delante:",
    "Interval:": "Intervalo:",
    "Try it with the end of the series": "Probarlo con el final de las series",
    "Hides the last steps, forecasts them and compares them with what happened.":
        "Esconde los últimos pasos, los pronostica y los compara con lo que pasó.",
    "Series:": "Serie:",
    "Connect a series to forecast it.": "Conecta una serie para pronosticarla.",
    "Known": "Conocido",
    "Forecast": "Pronóstico",
    "Test: hidden end": "Prueba: final escondido",
    "Interval of {}, with that of 50% inside": "Intervalo del {}, con el del 50 % dentro",
    "Monday to Friday only: weekends are not forecast.":
        "Solo de lunes a viernes: los fines de semana no se pronostican.",
    "Covariates known ahead: {}": "Covariables conocidas en el futuro: {}",
    "{} is not a model for time series.": "{} no es un modelo de series temporales.",
    "This model forecasts one series at a time.": "Este modelo pronostica una serie cada vez.",
    "This model is not fitted to the data: it has no fitted values.":
        "Este modelo no se ajusta a los datos: no tiene valores ajustados.",
    "Fit the model to a series first.": "Ajusta antes el modelo a una serie.",
    # - Foundation Embeddings -
    "Choose a folder…": "Elegir una carpeta…",
    "Folder with images": "Carpeta con imágenes",
    "Each subfolder is a class.": "Cada subcarpeta es una clase.",
    "From the data connected: {} rows": "De los datos conectados: {} filas",
    "Map": "Mapa",
    "Place them:": "Colocarlas:",
    "Quick (PCA)": "Rápido (PCA)",
    "By groups (t-SNE)": "Por grupos (t-SNE)",
    "Color:": "Color:",
    "(no color)": "(sin color)",
    "Size:": "Tamaño:",
    "See the whole map": "Ver todo el mapa",
    "Drawing the map…": "Dibujando el mapa…",
    "Choose a folder with images, or connect a table that has them.":
        "Elige una carpeta con imágenes, o conecta una tabla que las tenga.",
    "The folder {} is not known on this computer: choose it again.":
        "En este ordenador no se sabe dónde está la carpeta {}: elígela de nuevo.",
    "The data has no rows.": "Los datos no tienen filas.",
    "None of the images can be used: {}.": "No se puede usar ninguna de las imágenes: {}.",
    "{} images, {} columns.": "{} imágenes, {} columnas.",
    "Selected: {}.": "Seleccionadas: {}.",
    "The most alike image is of the same class in {} of the cases; at random, it would be in {}.":
        "La imagen más parecida es de la misma clase en el {} de los casos; al azar lo sería en "
        "el {}.",
    "Alike images are close; the distance between far groups means nothing.":
        "Las imágenes parecidas quedan cerca; la distancia entre grupos lejanos no significa nada.",
    "The map keeps {} of the differences between the images.":
        "El mapa conserva el {} de las diferencias entre las imágenes.",
    "There are too few images for t-SNE: they are placed with PCA.":
        "Hay muy pocas imágenes para t-SNE: se colocan con PCA.",
    "Drag to select, use the wheel to zoom and the right button to move.":
        "Arrastra para seleccionar, amplía con la rueda y muévete con el botón derecho.",
    "and {} more": "y {} más",
    # - Model Explorer -
    "Filter": "Filtro",
    "Words in the name": "Palabras del nombre",
    "Data:": "Datos:",
    "Task:": "Tarea:",
    "Licence:": "Licencia:",
    "Fits on my computer": "Cabe en mi ordenador",
    "By its size, with the memory and the space of this computer. It is an estimate.":
        "Por su tamaño, con la memoria y el espacio de este ordenador. Es una estimación.",
    "Already downloaded": "Ya descargados",
    "Your data": "Tus datos",
    "Engine": "Motor",
    "What to look for, or nothing": "Qué buscar, o nada",
    "Any task": "Cualquier tarea",
    "Tables: classification": "Tablas: clasificación",
    "Tables: regression": "Tablas: regresión",
    "Time series: forecasting": "Series: pronóstico",
    "Images: classification": "Imágenes: clasificación",
    "Images: representation": "Imágenes: representación",
    "Images: classification by name": "Imágenes: clasificación por nombre",
    "Search in Hugging Face": "Buscar en Hugging Face",
    "Asking Hugging Face…": "Preguntando a Hugging Face…",
    "Downloads": "Descargas",
    "Updated": "Actualizado",
    "Usable": "Usable",
    "If this add-on knows how to use it.": "Si este add-on sabe usarlo.",
    "Task": "Tarea",
    "Area": "Área",
    "Area: {}": "Área: {}",
    "Any area": "Cualquier área",
    "Among the models already fetched.": "Entre los modelos ya traídos.",
    "What its authors declare. It may do others that they do not say.":
        "Lo que declaran sus autores. Puede que haga otras que no dicen.",
    "It is what its authors declare. It may do others that they do not say.":
        "Es lo que declaran sus autores. Puede que haga otras que no dicen.",
    "Its representation of the images can also be used.":
        "También se puede usar su representación de las imágenes.",
    "Reviewed for this add-on.": "Revisado para este add-on.",
    "Where its authors say it is useful, by its labels and the data it was trained with. General: "
    "not for one area only. A dash: they do not say it.":
        "Dónde dicen sus autores que es útil, por sus etiquetas y los datos con los que se entrenó. "
        "General: no es para una sola área. Un guion: no lo dicen.",
    "Its authors do not declare any area, or not one that this add-on recognises.":
        "Sus autores no declaran ningún área, o ninguna que este add-on reconozca.",
    "Its authors report results on: {}": "Sus autores publican resultados con: {}",
    "Its authors declare it in its labels.": "Lo declaran sus autores en sus etiquetas.",
    "By the data sets that its authors declare.": "Por los conjuntos de datos que declaran sus "
                                                  "autores.",
    "By its family of models, reviewed for this add-on.":
        "Por su familia de modelos, revisada para este add-on.",
    "Among the reviewed models, these also do it: {}":
        "Entre los modelos revisados, también lo hacen: {}",
    "Few of them are so.": "Hay pocos así.",
    "None of them is so.": "No hay ninguno así.",
    "General": "General", "Health": "Salud", "Biology": "Biología",
    "Chemistry and materials": "Química y materiales", "Finance": "Finanzas", "Energy": "Energía",
    "Climate and Earth": "Clima y Tierra", "Physics and engineering": "Física e ingeniería",
    "Commerce": "Comercio", "Transport": "Transporte", "Computing": "Informática",
    "Law and documents": "Derecho y documentos",
    "Classif.": "Clasif.", "Regr.": "Regr.", "Forecast.": "Pronóst.",
    "Repr.": "Repr.", "By name": "Por nombre", "{} and {}": "{} y {}",
    "Green: free to use. Orange: read its terms.":
        "Verde: uso libre. Naranja: lee sus condiciones.",
    "In the last month, according to Hugging Face.": "En el último mes, según Hugging Face.",
    "Not yet": "Todavía no",
    "Its authors ask to request access": "Sus autores piden solicitar acceso",
    "Unknown licence": "Licencia desconocida",
    "Reviewed models": "Modelos revisados",
    "More in Hugging Face": "Más en Hugging Face",
    "Thousands of models that other people publish. Searching asks Hugging Face for a list: your "
    "data are not sent.":
        "Miles de modelos que publican otras personas. Al buscar se pide una lista a Hugging Face: "
        "tus datos no se envían.",
    "{} of the {} models fetched.": "{} de los {} modelos traídos.",
    "Hugging Face has more.": "En Hugging Face hay más.",
    "Hugging Face has no more that fit.": "En Hugging Face no hay más así.",
    "This add-on can use few of them.": "Este add-on sabe usar pocos de ellos.",
    "This add-on cannot use any of them yet.": "Este add-on todavía no sabe usar ninguno.",
    "Ask for more, or see them all.": "Pide más, o mira todos.",
    "See them all.": "Mira todos.",
    "See them all": "Ver todos",
    "More models": "Más modelos",
    "Only those I can use": "Solo los que puedo usar",
    "Those that this add-on knows how to use and can get.":
        "Los que este add-on sabe usar y puede conseguir.",
    "Approximate, according to Hugging Face. The exact one, when looking inside.":
        "Aproximado, según Hugging Face. El exacto, al mirar por dentro.",
    "Exact size of the download.": "Tamaño exacto de la descarga.",
    "Hugging Face does not give its size in the list. It may be seen when looking inside.":
        "Hugging Face no da su tamaño en la lista. Quizá se vea al mirar por dentro.",
    "The last time its authors changed it in Hugging Face.":
        "La última vez que sus autores lo cambiaron en Hugging Face.",
    "Unsafe": "No seguro",
    "Its main folder has no weights in the safe format (.safetensors).":
        "En su carpeta principal no hay pesos en el formato seguro (.safetensors).",
    "On request": "A petición",
    "Sign in": "Con cuenta",
    "Yes, signing in with its authors": "Sí, iniciando sesión con sus autores",
    "The tasks that did answer have no model that fits.":
        "En las tareas que han respondido no hay ningún modelo así.",
    "Not everything could be asked ({}).": "No se ha podido preguntar por todo ({}).",
    "Press More models to ask again.": "Pulsa Más modelos para volver a preguntar.",
    "Choose one to download it or to look inside. They have not been reviewed for this add-on.":
        "Elige uno para descargarlo o mirarlo por dentro. No están revisados para este add-on.",
    "Hugging Face has no model that fits. Try with other words, or with any task.":
        "En Hugging Face no hay ningún modelo así. Prueba con otras palabras o con cualquier "
        "tarea.",
    "■ tables &nbsp; ▲ time series &nbsp; ● images &nbsp;&nbsp;&nbsp; <span style='color:{}'>free "
    "to use</span> &nbsp; <span style='color:{}'>research only</span> &nbsp;&nbsp;&nbsp; filled: on "
    "this computer":
        "■ tablas &nbsp; ▲ series &nbsp; ● imágenes &nbsp;&nbsp;&nbsp; <span style='color:{}'>uso "
        "libre</span> &nbsp; <span style='color:{}'>solo investigación</span> &nbsp;&nbsp;&nbsp; "
        "relleno: en este ordenador",
    "{} of {} models": "{} de {} modelos",
    "Download size": "Tamaño de la descarga",
    "your data ✓": "tus datos ✓",
    "Already on this computer": "Ya está en este ordenador",
    "It can be used with your data": "Se puede usar con tus datos",
    "Connect data to see which models can use them, and to try the downloaded ones.":
        "Conecta datos para ver qué modelos los admiten y para probar los descargados.",
    "{} of the models shown can use them.": "{} de los modelos que se ven los admiten.",
    "Choose a model to see it.": "Elige un modelo para verlo.",
    "Its page: {}": "Su página: {}",
    "Trained with: {}": "Entrenado con: {}",
    "Not for your data:": "No es para tus datos:",
    "This add-on does not know how to use this family of models yet.":
        "Este add-on todavía no sabe usar esta familia de modelos.",
    "Try with my data": "Probar con mis datos",
    "Trying it with your data…": "Probándolo con tus datos…",
    "Tried with your data": "Probado con tus datos",
    "Look inside": "Mirar por dentro",
    "It draws its layers. It uses the network, but it does not download the model.":
        "Dibuja sus capas. Usa la red, pero no descarga el modelo.",
    "Its authors ask to request access on its page, and this add-on cannot do that.":
        "Sus autores piden solicitar acceso en su página, y este add-on no puede hacerlo.",
    "Go to its page": "Ir a su página",
    "Nothing is sent to other widgets until you choose a model.":
        "No se envía nada a otros widgets hasta que elijas un modelo.",
    "Nothing is sent to other widgets: this model cannot be used.":
        "No se envía nada a otros widgets: este modelo no se puede usar.",
    "Nothing is sent to other widgets until it is downloaded.":
        "No se envía nada a otros widgets hasta que esté descargado.",
    "It is sent to other widgets, but they cannot use it until it is downloaded.":
        "Se envía a otros widgets, pero no podrán usarlo hasta que esté descargado.",
    "On this computer. It is being sent to other widgets.":
        "En este ordenador. Se está enviando a otros widgets.",
    "Downloading {} meanwhile.": "Mientras, se descarga {}.",
    "Downloading {} meanwhile: {} %.": "Mientras, se descarga {}: {} %.",
    "{} is waiting for you to confirm its download.": "{} espera a que confirmes su descarga.",
    "{} has not been downloaded.": "{} no se ha descargado.",
    "{} is now on this computer. It is not sent, because it is not the chosen one.":
        "{} ya está en este ordenador. No se envía porque no es el elegido.",
    "Choose it": "Elegirlo",
    "Reading its description, without downloading it…":
        "Leyendo su descripción, sin descargarlo…",
    "Inside, block by block": "Por dentro, bloque a bloque",
    "Its layers can be seen once it is downloaded: its file has no index.":
        "Sus capas se podrán ver cuando esté descargado: su fichero no lleva índice.",
    "{} smaller blocks": "{} bloques más pequeños",
    "and {} more": "y {} más",
    "Delete {}": "Borrar {}",
    "Delete from this computer…": "Borrar de este ordenador…",
    "{} is deleted from this computer. To use it again you will have to download it ({}).":
        "{} se borra de este ordenador. Para volver a usarlo tendrás que descargarlo ({}).",
    # - probar con los datos -
    "Accuracy": "Acierto",
    "Log loss": "Pérdida logarítmica",
    "RMSE": "RMSE",
    "R²": "R²",
    "Relative error (MASE)": "Error relativo (MASE)",
    "Mean error (MAE)": "Error medio (MAE)",
    "Logistic regression": "Regresión logística",
    "Linear regression": "Regresión lineal",
    "Always the most frequent class": "Siempre la clase más frecuente",
    "Always the mean": "Siempre la media",
    "Repeat the last value": "Repetir el último valor",
    "Repeat the last cycle": "Repetir el último ciclo",
    "The reference failed: {}": "La referencia ha fallado: {}",
    "Each row is predicted by a model that has not seen it ({} parts).":
        "Cada fila la predice un modelo que no la ha visto ({} partes).",
    "The last {} steps of each series are hidden and then forecast.":
        "Se esconden los últimos {} pasos de cada serie y se pronostican.",
    "To try a model, at least {} rows with a known target are needed.":
        "Para probar un modelo hacen falta al menos {} filas con el objetivo conocido.",
    "All the rows are of the same class: there is nothing to tell apart.":
        "Todas las filas son de la misma clase: no hay nada que distinguir.",
    "The series are too short to hide their end and try the model.":
        "Las series son demasiado cortas para esconder su final y probar el modelo.",
    "{} images cannot be used and are left out: {}.":
        "{} imágenes no se pueden usar y se quedan fuera: {}.",
    "There is nothing to compare it with.": "No hay con qué compararlo.",
    "(the lower, the better)": "(cuanto más bajo, mejor)",
    "In {}{}, it improves on the simple references with these data.":
        "En {}{}, mejora a las referencias sencillas con estos datos.",
    "In {}{}, it does not improve on the simple references with these data.":
        "En {}{}, no mejora a las referencias sencillas con estos datos.",
    "The {} interval contains {} of the hidden values.":
        "El intervalo del {} contiene el {} de los valores escondidos.",
    "Tried with {} of {} rows.": "Probado con {} de {} filas.",
    "Tried with {} of {} series.": "Probado con {} de {} series.",
    "The model took {}.": "El modelo ha tardado {}.",
    # - datos -
    "The engine that runs the models is not ready: install it or repair it in Model Explorer.":
        "El motor que hace funcionar los modelos no está listo: instálalo o repáralo en Model "
        "Explorer.",
    "{} is not on this computer: get it in Model Explorer.":
        "{} no está en este ordenador: consíguelo en Model Explorer.",
    "The data has several targets: choose one with Select Columns.":
        "Los datos tienen varios objetivos: elige uno con Select Columns.",
    "The data has no target: choose one with Select Columns.":
        "Los datos no tienen objetivo: elige uno con Select Columns.",
    "{} cannot do this task.": "{} no puede hacer esta tarea.",
    "{} is a model for time series: use it in Foundation Forecaster.":
        "{} es un modelo de series temporales: úsalo en Foundation Forecaster.",
    "The data has no column with images.": "Los datos no tienen ninguna columna con imágenes.",
    "The folder {} does not exist.": "La carpeta {} no existe.",
    "There are no images in {}.": "No hay imágenes en {}.",
    "There are more than {} images in the folder.": "Hay más de {} imágenes en la carpeta.",
    "{} does not give a representation of the images.":
        "{} no da una representación de las imágenes.",
    "There is no image file of this computer in this row.":
        "En esta fila no hay ningún fichero de imagen de este ordenador.",
    "{} images cannot be used: {}. Remove them, for example with Foundation Embeddings.":
        "{} imágenes no se pueden usar: {}. Quítalas, por ejemplo con Foundation Embeddings.",
    "The data has no numeric column to forecast.":
        "Los datos no tienen ninguna columna numérica que pronosticar.",
    "The data has a target and no column of time: it is a table, not a series.":
        "Los datos tienen un objetivo y ninguna columna de tiempo: son una tabla, no una serie.",
    "Choose at least one column to forecast.": "Elige al menos una columna que pronosticar.",
    "The series are too short: at least {} values are needed.":
        "Las series son demasiado cortas: hacen falta al menos {} valores.",
    "{} series have fewer than {} values and are left out: {}":
        "{} series tienen menos de {} valores y se quedan fuera: {}",
    "The rows were not in order of time: they have been sorted.":
        "Las filas no estaban por orden de tiempo: se han ordenado.",
    "{} rows repeat a moment of time: the last one of each is used.":
        "{} filas repiten un instante: se usa la última de cada uno.",
    "{} rows without a value in {} are not used.": "{} filas sin valor en {} no se usan.",
    "{} rows without a time are not used.": "{} filas sin tiempo no se usan.",
    "{} steps are missing in the data: the model sees them as gaps.":
        "Faltan {} pasos en los datos: el modelo los ve como huecos.",
    "The times are not evenly spaced: the model takes the values as if they were.":
        "Los instantes no están a la misma distancia: el modelo toma los valores como si lo "
        "estuvieran.",
    "The future covariates have none of the chosen columns.":
        "Las covariables futuras no tienen ninguna de las columnas elegidas.",
    "The future covariates have no column {}: their rows cannot be matched.":
        "Las covariables futuras no tienen la columna {}: no se pueden casar sus filas.",
    "{} is missing in {} of the {} steps ahead: only its past is used.":
        "{} falta en {} de los {} pasos siguientes: solo se usa su pasado.",
}
