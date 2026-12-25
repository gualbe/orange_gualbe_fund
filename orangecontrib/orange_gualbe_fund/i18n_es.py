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
    # - medidas y evaluaciones -
    "Brier score": "Puntuación de Brier",
    "Calibration error": "Error de calibración",
    "Quantile loss": "Pérdida de cuantiles",
    "Interval coverage": "Cobertura del intervalo",
    "Interval width": "Anchura del intervalo",
    "Draft": "Borrador",
    "Validated": "Validada",
    "Active": "Activa",
    "Archived": "Archivada",
    "Reference": "Referencia",
    "Imported, not measured here": "Importada, sin medir aquí",
    "Improves on the best reference": "Mejora a la mejor referencia",
    "Does not improve on the best reference": "No mejora a la mejor referencia",
    "This version": "Esta versión",
    "{} cuts": "{} cortes",
    "data {}": "datos {}",
    "{} series": "{} series",
    "{} rows": "{} filas",
    # - Model Registry -
    "Where it comes from": "De dónde sale",
    "Kind": "Tipo",
    "Repository": "Repositorio",
    "Exact commit": "Commit exacto",
    "Base model": "Modelo base",
    "Comes from": "Sale de",
    "Terms of use": "Condiciones de uso",
    "Restricted": "Restringido",
    "Forbids": "Prohíbe",
    "What it does": "Qué hace",
    "Tasks": "Tareas",
    "Family": "Familia",
    "How it was made": "Cómo se hizo",
    "Seed": "Semilla",
    "Data it learnt from": "De qué datos aprendió",
    "Libraries": "Bibliotecas",
    "sharing it": "compartirlo",
    "training other models with what it answers": "entrenar otros modelos con lo que contesta",
    "commercial use": "el uso comercial",
    "Their evaluations are of different data: their figures cannot be compared.":
        "Sus evaluaciones son de datos distintos: sus cifras no se pueden comparar.",
    "Their evaluations are of the same data, but divided in different ways: their figures cannot be "
    "compared.":
        "Sus evaluaciones son de los mismos datos, pero partidos de otra forma: sus cifras no se pueden "
        "comparar.",
    "Their evaluations are of different tasks: their figures cannot be compared.":
        "Sus evaluaciones son de tareas distintas: sus cifras no se pueden comparar.",
    "Their evaluations do not say which data they are of: their figures cannot be compared.":
        "Sus evaluaciones no dicen de qué datos son: sus cifras no se pueden comparar.",
    "Versions": "Versiones",
    "From a file": "Desde un fichero",
    "Import a model…": "Importar un modelo…",
    "Show the archived ones": "Ver las archivadas",
    "Write here what you want to remember about it": "Escribe aquí lo que quieras recordar de ella",
    "Your notes:": "Tus notas:",
    "Only what is different": "Solo lo que cambia",
    "Compare it with:": "Compararla con:",
    "Activate": "Activar",
    "Go back to the previous one": "Volver a la anterior",
    "Archive": "Archivar",
    "Take out of the archive": "Sacar del archivo",
    "Export…": "Exportar…",
    "Delete…": "Borrar…",
    "Clean up…": "Limpiar…",
    "Choose where…": "Elegir dónde…",
    "Export it first…": "Exportarla antes…",
    "{} has been deleted: {} freed.": "{} se ha borrado: {} liberados.",
    "Its evaluations come from the file: they were not measured on this computer.":
        "Sus evaluaciones vienen del fichero: no se han medido en este ordenador.",
    "It tunes {}": "Ajusta {}",
    "It comes from {}": "Sale de {}",
    "Weights that no version uses: {}": "Pesos que no usa ninguna versión: {}",
    "Interrupted downloads: {}. They would start again from the beginning":
        "Descargas a medias: {}. Tendrían que empezar otra vez desde el principio",
    "Clean up": "Limpiar",
    "{} freed.": "{} liberados.",
    "Models and versions": "Modelos y versiones",
    "The file takes its weights, its history and its evaluations, but none of your data.":
        "El fichero lleva sus pesos, su historia y sus evaluaciones, pero ninguno de tus datos.",
    "Takes": "Ocupa",
    "Shared": "Compartido",
    "There are no models on this computer yet.<br>Download one with Model Explorer, or import a file.":
        "Todavía no hay modelos en este ordenador.<br>Descarga uno con Model Explorer o importa un "
        "fichero.",
    "The version it came from is no longer here.": "La versión de la que salía ya no está aquí.",
    "There is no other copy: export it first if you may need it.":
        "No hay otra copia: expórtala antes si puedes necesitarla.",
    "Archive it instead": "Mejor archivarla",
    "Stopped: nothing has been saved.": "Parado: no se ha guardado nada.",
    "Exporting…": "Exportando…",
    "Checking and importing…": "Comprobando e importando…",
    "No": "No",
    "Measured with the same data and the same cuts ({}).":
        "Medidas con los mismos datos y los mismos cortes ({}).",
    "Some of these figures are imported: they were not measured here.":
        "Algunas de estas cifras son importadas: no se han medido aquí.",
    "The engine is removed in Model Explorer.": "El motor se quita en Model Explorer.",
    "Some versions cannot be read, so it is not known which weights are no longer needed: none are "
    "deleted.":
        "Hay versiones que no se pueden leer, así que no se sabe qué pesos sobran: no se borra ninguno.",
    "Export {}": "Exportar {}",
    "What you would get back by deleting it": "Lo que recuperarías al borrarlo",
    "Files that other versions also use: they are saved only once":
        "Ficheros que también usan otras versiones: se guardan una sola vez",
    "Not evaluated yet": "Sin evaluar",
    "To activate it, evaluate it first with Foundation Evaluation.":
        "Para activarla, evalúala antes con Foundation Evaluation.",
    "Choose a model in the list.": "Elige un modelo de la lista.",
    "The other widgets do not offer it in their lists.":
        "Los demás widgets no la ofrecen en sus listas.",
    "{} is deleted from this computer. This cannot be undone.":
        "{} se borra de este ordenador. No se puede deshacer.",
    "It frees {}.": "Libera {}.",
    "Exported models": "Modelos exportados",
    "It has not been imported: its terms of use have not been accepted.":
        "No se ha importado: no se han aceptado sus condiciones de uso.",
    "Exported.": "Exportado.",
    "Evaluations": "Evaluaciones",
    "Not evaluated yet. Foundation Evaluation measures it with your data and can save the result here.":
        "Sin evaluar. Foundation Evaluation la mide con tus datos y puede guardar aquí el resultado.",
    "Downloaded": "Descargado",
    "Your own": "Propio",
    "No longer here": "Ya no está",
    "Everything known about them is the same.": "Todo lo que se sabe de ellas es igual.",
    "To compare, there must be at least two models.": "Para comparar tiene que haber al menos dos modelos.",
    "Measuring…": "Midiendo…",
    "In all: {} of models, {} of engine and {} of leftovers.":
        "En total: {} de modelos, {} de motor y {} de restos.",
    "This is what is going to be deleted:": "Esto es lo que se va a borrar:",
    "None of your models or versions is touched. This cannot be undone.":
        "No se toca ninguno de tus modelos ni versiones. No se puede deshacer.",
    "Include its base model, {} ({} more)": "Incluir su modelo base, {} ({} más)",
    "State": "Estado",
    "Last evaluation": "Última evaluación",
    "Date": "Fecha",
    "The other {} are also used by other versions, and stay.":
        "Los otros {} los usan también otras versiones, y se quedan.",
    "Its notes are lost.": "Se pierden sus notas.",
    "Its {} evaluations and its notes are lost.": "Se pierden sus {} evaluaciones y sus notas.",
    "These versions come from it. They keep working, but they lose their history: {}":
        "Estas versiones salen de ella. Siguen funcionando, pero pierden su historia: {}",
    "To use it again you will have to download it ({}).":
        "Para volver a usarlo tendrás que descargarlo ({}).",
    "The workflows that use it will say that it is missing.":
        "Los flujos que lo usen dirán que falta.",
    "From {}, commit {}": "De {}, commit {}",
    "Imported from a file on {}": "Importada de un fichero el {}",
    "{} belong to a download or a calculation in progress: they are not touched.":
        "{} son de una descarga o un cálculo en marcha: no se tocan.",
    "Details": "Ficha",
    "Compare": "Comparar",
    "Space on disk": "Espacio en disco",
    "{} downloaded and {} of your own": "Descargados: {}. Propios: {}",
    "Before it, version {} was active.": "Antes estaba activa la versión {}.",
    "{} was already here.": "{} ya estaba aquí.",
    "{} has been imported.": "{} se ha importado.",
    "a version that is no longer here": "una versión que ya no está",
    "Trained on:": "Entrenado con:",
    "Versions that come from it: {}": "Versiones que salen de ella: {}",
    "Not evaluated yet: {}": "Sin evaluar: {}",
    "Engine for Python {}": "Motor para Python {}",
    "None of your versions comes from it yet.": "Ninguna de tus versiones sale todavía de él.",
    "{} is not on this computer: get it in Model Explorer, or import it.":
        "{} no está en este ordenador: consíguelo en Model Explorer o impórtalo.",
    "{} versions cannot be read, and nothing of theirs is deleted: {}":
        "{} versiones no se pueden leer, y no se borra nada suyo: {}",
    "Its licence forbids {}.": "Su licencia prohíbe {}.",
    "{} more details are the same.": "Hay {} datos más que son iguales.",

    # - Foundation Evaluation -
    "Time of one cut (the median). Loading happens only once and is not included.":
        "Tiempo de un corte (la mediana). La carga ocurre una sola vez y no está incluida.",
    "The same means a difference of less than one part in a thousand, or what two rows change: "
    "the processor and the graphics card do not round alike.":
        "Lo mismo quiere decir una diferencia menor que una parte en mil, o lo que cambian dos "
        "filas: el procesador y la tarjeta gráfica no redondean igual.",
    "Each series counts once, with the average of its origins (t test between series).":
        "Cada serie cuenta una vez, con la media de sus orígenes (prueba t entre series).",
    "Test corrected because the cuts share rows (Nadeau and Bengio).":
        "Prueba corregida porque los cortes comparten filas (Nadeau y Bengio).",
    "Repeated: it gives the same.": "Repetida: sale lo mismo.",
    "Repeated: it does not give the same.": "Repetida: no sale lo mismo.",
    "No model could be evaluated.": "No se ha podido evaluar ningún modelo.",
    "No reference could be calculated: there is nothing to compare it with.":
        "No se ha podido calcular ninguna referencia: no hay con qué compararlo.",
    "{} improves on the best reference, {}: {}": "{} mejora a la mejor referencia, {}: {}",
    "The difference may be due to chance.": "La diferencia puede deberse al azar.",
    "The quantile loss and the width are in the units of the relative error.":
        "La pérdida de cuantiles y la anchura están en las unidades del error relativo.",
    "{} does worse than the best reference, {}: {}":
        "{} queda peor que la mejor referencia, {}: {}",
    "There are too few series to know whether the difference is chance.":
        "Hay muy pocas series para saber si la diferencia se debe al azar.",
    "There are too few cuts to know whether the difference is chance.":
        "Hay muy pocos cortes para saber si la diferencia se debe al azar.",
    "Each figure is the average of the cuts ({} finished, with {}). The best one, in green.":
        "Cada cifra es la media de los cortes ({} terminados, con {}). La mejor, en verde.",
    "Cost": "Coste",
    "{} against {}": "{} frente a {}",
    "{} does better here than the best reference, {}: {}":
        "{} queda aquí mejor que la mejor referencia, {}: {}",
    "{} does not improve on the best reference, {}: {}":
        "{} no mejora a la mejor referencia, {}: {}",
    "The interval should contain {} of the values.":
        "El intervalo debería contener el {} de los valores.",
    "The p values are corrected for making {} comparisons (Holm); the intervals are those of each "
    "one on its own.":
        "Los valores p están corregidos por hacer {} comparaciones (Holm); los intervalos son los de "
        "cada una por separado.",
    "Improvement": "Mejora",
    "95% interval": "Intervalo del 95 %",
    "Chance": "Azar",
    "Learning": "Aprender",
    "Predicting": "Predecir",
    "Loading": "Cargar",
    "Run on": "Calculado en",
    "The engine has used up to {} of memory, with everything loaded.":
        "El motor ha llegado a usar {} de memoria, con todo cargado.",
    "It cannot be repeated: the connected data is not the data of that evaluation.":
        "No se puede repetir: los datos conectados no son los de esa evaluación.",
    "It cannot be repeated: the data is the same, but it is divided in another way.":
        "No se puede repetir: los datos son los mismos, pero se dividen de otra forma.",
    "Different now: {}.": "Ahora es distinto: {}.",
    "Without intervals: {}.": "Sin intervalos: {}.",
    "Improvement in {}": "Mejora en {}",
    "So far, with {} of the {} cuts:": "Hasta ahora, con {} de los {} cortes:",
    "{} to {}": "{} a {}",
    "when predicting": "al predecir",
    "Saved": "Guardada",
    "Saved evaluations": "Evaluaciones guardadas",
    "Now": "Ahora",
    "{} has failed and has no figures:": "{} ha fallado y no tiene cifras:",
    "Models": "Modelos",
    "How to divide the data": "Cómo dividir los datos",
    "Fewer rows, at random:": "Menos filas, al azar:",
    "Compare by:": "Comparar por:",
    "Save this evaluation in the model": "Guardar esta evaluación en el modelo",
    "Mark as validated": "Marcar como validada",
    "Repeat the last one saved": "Repetir la última guardada",
    "Evaluate": "Evaluar",
    "Columns:": "Columnas:",
    "One for each:": "Una por cada:",
    "Origins:": "Orígenes:",
    "How many times each series is cut and its next steps are forecast. No origin sees what comes"
    " after it.":
        "Cuántas veces se corta cada serie y se pronostican sus pasos siguientes. Ningún origen "
        "ve lo que viene después.",
    "Parts:": "Partes:",
    "Each part is predicted by a model that learns from the others.":
        "Cada parte la predice un modelo que aprende de las demás.",
    "Repetitions:": "Repeticiones:",
    "How many times all the data is divided again, in another way.":
        "Cuántas veces se vuelven a dividir todos los datos, de otra forma.",
    "Keep together:": "Sin separar:",
    "(nothing)": "(nada)",
    "Rows with the same value in this column (a patient, a shop…) always go in the same part, and"
    " the column is not used to predict.":
        "Las filas con el mismo valor en esta columna (un paciente, una tienda…) van siempre en "
        "la misma parte, y la columna no se usa para predecir.",
    "Seed:": "Semilla:",
    "The same seed divides the same data in the same way.":
        "La misma semilla divide los mismos datos de la misma forma.",
    "Result": "Resultado",
    "Chart": "Gráfico",
    "There is nothing to save yet: evaluate it first.":
        "Aún no hay nada que guardar: evalúalo primero.",
    "It has failed: there is nothing to save.": "Ha fallado: no hay nada que guardar.",
    "Only a finished evaluation can be saved.": "Solo se puede guardar una evaluación terminada.",
    "This evaluation is already saved.": "Esta evaluación ya está guardada.",
    "How it was measured": "Cómo se ha medido",
    "Conclusion": "Conclusión",
    "There are no results yet.": "Aún no hay resultados.",
    "The time left will be known after the first cut.":
        "Lo que falta se sabrá tras el primer corte.",
    "Continue": "Seguir",
    "Try again what failed": "Reintentar lo que ha fallado",
    "Connect the data to evaluate the models with.":
        "Conecta los datos con los que evaluar los modelos.",
    "Is it as sure as it says?": "¿Acierta tanto como dice?",
    "Each series": "Cada serie",
    "Each cut": "Cada corte",
    "Steps ahead": "Pasos por delante",
    "The lower, the better.": "Cuanto más bajo, mejor.",
    "Its last evaluation does not show that it improves on the best reference: it can be validated, "
    "but it will be shown like that.":
        "Su última evaluación no demuestra que mejore a la mejor referencia: se puede validar, pero se "
        "enseñará así.",
    "Better here than the best reference, but it may be chance":
        "Aquí queda mejor que la mejor referencia, pero puede ser azar",
    "It has no saved evaluations yet.": "Aún no tiene evaluaciones guardadas.",
    "Origins": "Orígenes",
    "About {} left.": "Quedan unos {}.",
    "These results are of the previous settings: press Evaluate to redo them.":
        "Estos resultados son de los ajustes anteriores: pulsa Evaluar para rehacerlos.",
    "What they were trained on": "Con qué se entrenaron",
    "If your data is public, it may be in there. A model that has already seen it does better "
    "here than it would with new data.":
        "Si tus datos son públicos, pueden estar ahí. Un modelo que ya los ha visto queda aquí "
        "mejor de lo que quedaría con datos nuevos.",
    "Error at each step ahead": "Error en cada paso",
    "The charts appear when the evaluation finishes.":
        "Los gráficos salen cuando termina la evaluación.",
    "How sure it was": "Lo seguro que estaba",
    "How often it was right": "Las veces que acertó",
    "On the dashed line, it is right as often as it says; below it, it is too sure.":
        "En la línea de trazos acierta tanto como dice; por debajo, se confía demasiado.",
    "Level of the quantile": "Nivel del cuantil",
    "Share of the values below it": "Parte de los valores que queda por debajo",
    "On the dashed line, its intervals are as wide as they should be.":
        "En la línea de trazos, sus intervalos son tan anchos como deben.",
    "Cut": "Corte",
    "Rows": "Filas",
    "Parts": "Partes",
    "Repetitions": "Repeticiones",
    "Finished.": "Terminado.",
    "Keep together": "Sin separar",
    "{} calculations left.": "Quedan {} cálculos.",
    "Press Evaluate: each model is measured with the same cuts as {}.":
        "Pulsa Evaluar: cada modelo se mide con los mismos cortes que {}.",
    "It will take about {}.": "Tardará unos {}.",
    "With fewer rows it takes less.": "Con menos filas tarda menos.",
    "is not on this computer: get it in Model Explorer":
        "no está en este ordenador: consíguelo en Model Explorer",
    # - Model Trainer -
    "Measured with rows it may already know": "Medido con filas que quizá ya conoce",
    "Nothing can be concluded: the models may already know these rows.":
        "No se puede concluir nada: puede que los modelos ya conozcan estas filas.",
    "Nothing can be concluded with these rows: the model may already know them.":
        "Con estas filas no se puede concluir nada: puede que el modelo ya las conozca.",
    "It cannot be saved: the model may already know these rows. Use the Held-out Data of Model "
    "Trainer.":
        "No se puede guardar: puede que el modelo ya conozca estas filas. Usa la salida Held-out "
        "Data de Model Trainer.",
    "Small adjustments (LoRA)": "Pequeños ajustes (LoRA)",
    "Only the output": "Solo la salida",
    "From scratch": "Desde cero",
    "It has done all its steps.": "Ha dado todos sus pasos.",
    "It has stopped because it was no longer improving.": "Ha parado porque ya no mejoraba.",
    "It has stopped because it became unstable.": "Ha parado porque se ha vuelto inestable.",
    "You have finished it before its last step.": "Lo has terminado antes de su último paso.",
    "Step": "Paso",
    "Error (the lower, the better)": "Error (cuanto más bajo, mejor)",
    "Measured with what was set aside before training ({}): the model has not seen it.":
        "Medido con lo que se apartó antes de entrenar ({}): el modelo no lo ha visto.",
    "It improves on {}: {}.": "Mejora a {}: {}.",
    "It is what to expect: that one learnt from millions of examples.":
        "Es lo esperable: ese aprendió de millones de ejemplos.",
    "Step {} of {}": "Paso {} de {}",
    "The time left will be known after a few steps.":
        "El tiempo que queda se sabrá tras unos pasos.",
    "Best at step {} of {}.": "Lo mejor, en el paso {} de {}.",
    "It took {}.": "Ha tardado {}.",
    "The chance is estimated by comparing the series one by one.":
        "El azar se estima comparando las series una a una.",
    "The chance is estimated by drawing those rows again 1,000 times.":
        "El azar se estima volviendo a sortear esas filas 1.000 veces.",
    "It does worse than {}: {}.": "Va peor que {}: {}.",
    "{} steps per second": "{} pasos por segundo",
    "Trained on: {}.": "Entrenado en: {}.",
    "It does better here than {}, but it may be chance: {}.":
        "Aquí va mejor que {}, pero puede ser casualidad: {}.",
    "It does not improve on {}: {}.": "No mejora a {}: {}.",
    "With the validation data": "Con los datos de validación",
    "Best moment": "Mejor momento",
    "The new model could not be measured.": "No se ha podido medir el modelo nuevo.",
    "{} could not be measured.": "No se ha podido medir {}.",
    "Mini": "Mini",
    "Small": "Pequeño",
    "Medium": "Mediano",
    "How many times it corrects itself, at most.": "Cuántas veces se corrige, como mucho.",
    "How much it changes at each step. Too high and it becomes unstable; too low and it hardly "
    "learns.":
        "Cuánto cambia en cada paso. Demasiado alto y se vuelve inestable; demasiado bajo y "
        "apenas aprende.",
    "How many examples it looks at in each step. More of them need more memory.":
        "Cuántos ejemplos mira en cada paso. Con más, hace falta más memoria.",
    "How many rows it looks at in each step. More of them need more memory.":
        "Cuántas filas mira en cada paso. Con más, hace falta más memoria.",
    "How many steps of the past of each series it looks at.":
        "Cuántos pasos del pasado de cada serie mira.",
    "Every how many steps it is measured with the validation data.":
        "Cada cuántos pasos se mide con los datos de validación.",
    "How many measures without improving it waits before stopping. 0: it never stops early.":
        "Cuántas medidas sin mejorar espera antes de parar. 0: no para nunca antes de tiempo.",
    "It saves its progress and can go on later, even if you turn off the computer.":
        "Guarda lo que lleva y puede seguir más tarde, aunque apagues el equipo.",
    "It stops learning and keeps the best model so far.":
        "Deja de aprender y se queda con el mejor modelo hasta ahora.",
    "What is trained": "Qué se entrena",
    "The data": "Los datos",
    "How it learns": "Cómo aprende",
    "Choose the numbers myself": "Elegir yo los números",
    "Train": "Entrenar",
    "It learns from {} steps, decides when to stop with the next {} and sets aside the last {} "
    "to measure it.":
        "Aprende de {} pasos, decide cuándo parar con los {} siguientes y aparta los {} últimos "
        "para medirlo.",
    "Paused": "En pausa",
    "It adds a few numbers to a downloaded model and learns only those. The usual choice.":
        "Añade unos pocos números a un modelo descargado y aprende solo esos. Es lo habitual.",
    "It only changes the last layers of a downloaded model. The fastest one, and the one that "
    "changes it least.":
        "Solo cambia las últimas capas de un modelo descargado. Es lo más rápido y lo que menos "
        "lo cambia.",
    "A small model of your own that knows nothing at first. To learn how they work, or for very "
    "particular data.":
        "Un modelo pequeño tuyo que al principio no sabe nada. Para aprender cómo funcionan, o "
        "para datos muy particulares.",
    "Choose another": "Elegir otro",
    "Set aside:": "Apartar:",
    "What the model never sees while training. It is used to measure it at the end, and it comes "
    "out in Held-out Data.":
        "Lo que el modelo nunca ve al entrenar. Sirve para medirlo al final, y sale por Held-out "
        "Data.",
    "The same seed, with the same data and settings, trains the same model.":
        "La misma semilla, con los mismos datos y ajustes, entrena el mismo modelo.",
    "Go back to its settings": "Volver a sus ajustes",
    "Training": "Entrenamiento",
    "Measure it": "Medirlo",
    "It learns from {} images, decides when to stop with {} and sets aside {} to measure it.":
        "Aprende de {} imágenes, decide cuándo parar con {} y aparta {} para medirlo.",
    "It learns from {} rows, decides when to stop with {} and sets aside {} to measure it.":
        "Aprende de {} filas, decide cuándo parar con {} y aparta {} para medirlo.",
    "This training was saved by another version of the add-on: it cannot go on here.":
        "Este entrenamiento lo guardó otra versión del add-on: aquí no puede seguir.",
    "Disconnect the model or the design from the input first: it is what is being trained.":
        "Desconecta antes el modelo o el diseño de la entrada: es lo que se está entrenando.",
    "Delete a training": "Borrar un entrenamiento",
    "What": "Qué",
    "Progress": "Progreso",
    "Last saved": "Último guardado",
    "My model": "Mi modelo",
    "Continue training": "Seguir entrenando",
    "Unfinished": "Sin acabar",
    "How it is trained": "Cómo se entrena",
    "Running": "En marcha",
    "Finish now": "Terminar ya",
    "The connected data is not that of the training you chose: with this data it would be "
    "another one. The unfinished one is kept.":
        "Los datos conectados no son los del entrenamiento que has elegido: con estos sería "
        "otro. El que está sin acabar se conserva.",
    "(adjusted)": "(ajustado)",
    "Finishing…": "Terminando…",
    "When it finishes, here you will see the trained model next to the original one and to "
    "simple references, measured with rows that none of them has seen.":
        "Cuando acabe, aquí verás el modelo entrenado junto al original y a referencias "
        "sencillas, medidos con filas que ninguno ha visto.",
    "Paused trainings and those that were cut short. Each one goes on when the same data and "
    "settings come back.":
        "Entrenamientos en pausa y los que se cortaron a medias. Cada uno sigue cuando vuelven "
        "los mismos datos y ajustes.",
    "There are no unfinished trainings.": "No hay entrenamientos sin acabar.",
    "Delete «{}», at step {} of {}? Everything it has learnt is lost, and this cannot be undone.":
        "¿Borrar «{}», en el paso {} de {}? Se pierde todo lo que ha aprendido, y no se puede "
        "deshacer.",
    "Starts from": "Parte de",
    "Starts from {}": "Parte de {}",
    "Saving its progress…": "Guardando lo que lleva…",
    "A model trained from scratch here will not match the downloaded ones, which learnt from "
    "millions of examples: use it to learn how they work, or with very particular data.":
        "Un modelo entrenado aquí desde cero no igualará a los descargados, que aprendieron de "
        "millones de ejemplos: úsalo para aprender cómo funcionan, o con datos muy particulares.",
    "Measuring it with what was set aside…": "Midiéndolo con lo apartado…",
    "Dividing the data…": "Repartiendo los datos…",
    "Training has not improved the model with the validation data, so no new version is saved: "
    "use the original one.":
        "Entrenarlo no ha mejorado el modelo con los datos de validación, así que no se guarda "
        "una versión nueva: usa el original.",
    "Not in the list, because they cannot be adjusted: {}.":
        "No están en la lista, porque no se pueden ajustar: {}.",
    "Paused at step {} of {}.": "En pausa en el paso {} de {}.",
    "Paused at step {} of {}, saved on {}. It goes on from there, with the same result as "
    "without stopping.":
        "En pausa en el paso {} de {}, guardado el {}. Sigue desde ahí, con el mismo resultado "
        "que sin parar.",
    "The new version is a draft in Model Registry, with this measure saved.":
        "La versión nueva es un borrador en Model Registry, con esta medida guardada.",
    "The new version is a draft in Model Registry, without any measure yet.":
        "La versión nueva es un borrador en Model Registry, aún sin ninguna medida.",
    "Trained: {}.": "Entrenado: {}.",
    "It learns from {} and decides when to stop with {}. Nothing is set aside, so the new model "
    "will not be measured.":
        "Aprende de {} y decide cuándo parar con {}. No se aparta nada, así que el modelo nuevo "
        "no se medirá.",
    "It is being trained in another window, at step {} of {}.":
        "Se está entrenando en otra ventana, en el paso {} de {}.",
    "Validation Data is not used with series: they are always checked with what comes next in "
    "time.":
        "Con series no se usa Validation Data: siempre se comprueban con lo que viene después en "
        "el tiempo.",
    "Training of {}, running": "Entrenamiento de {}, en marcha",
    "Training of {}, paused": "Entrenamiento de {}, en pausa",
    "Unfinished trainings: {}.": "Entrenamientos sin acabar: {}.",
    "Paused trainings: {}. What they have learnt is lost":
        "Entrenamientos en pausa: {}. Se pierde lo que han aprendido",
    "The training of {}, at step {} of {}": "El entrenamiento de {}, en el paso {} de {}",
    "While learning": "Al aprender",
    # - Model Designer -
    "nothing to learn": "no aprende nada",
    "It learns to read whole tables, like TabICL: at the end it predicts yours without training "
    "again.":
        "Aprende a leer tablas enteras, como TabICL: al acabar predice las tuyas sin volver a "
        "entrenar.",
    "It learns to go on with a series from its past, like Chronos.":
        "Aprende a continuar una serie a partir de su pasado, como Chronos.",
    "It looks for shapes in the images, from small to large. The one that needs the fewest images.":
        "Busca formas en las imágenes, de pequeñas a grandes. Es el que menos imágenes necesita.",
    "It cuts the images into pieces and compares them. It needs more images than the "
    "convolutional one.":
        "Corta las imágenes en trozos y los compara. Necesita más imágenes que el convolucional.",
    "It starts from what a downloaded model already knows. With few data, this is what works best.":
        "Parte de lo que ya sabe un modelo descargado. Con pocos datos, es lo que mejor funciona.",
    "Template": "Plantilla",
    "Model to adjust": "Modelo que se ajusta",
    "Blocks": "Bloques",
    "Adjust a downloaded model": "Ajustar un modelo descargado",
    "Parameters": "Parámetros",
    "Size on disk": "Tamaño en el disco",
    "Memory to train it": "Memoria para entrenarlo",
    "Time to train it": "Tiempo para entrenarlo",
    "The time is estimated from what this computer took before.":
        "El tiempo se calcula con lo que este equipo ha tardado otras veces.",
    "The time was measured on an Apple M4 Max with its graphics card: other computers may take "
    "several times longer. Model Trainer gives the real one after a few steps.":
        "El tiempo se midió en un Apple M4 Max con su tarjeta gráfica: otros equipos pueden "
        "tardar varias veces más. Model Trainer da el real a los pocos pasos.",
    "Without data, it is estimated with an example: 1,000 rows or images, or a series of 1,000 "
    "steps.":
        "Sin datos, se calcula con un ejemplo: 1.000 filas o imágenes, o una serie de 1.000 pasos.",
    "It will not match the downloaded models, which learnt from millions of examples.":
        "No igualará a los modelos descargados, que han aprendido de millones de ejemplos.",
    "With numbers of your own": "Con números tuyos",
    "only the changes are saved": "solo se guardan los cambios",
    "up to {}": "hasta {}",
    "about {}, with {} steps": "unos {}, con {} pasos",
    "{}, of which only a few learn": "{}, y solo aprenden unos pocos",
    # - ficha de un entrenamiento -
    "Weight decay": "Freno de los pesos",
    "Horizon": "Horizonte",
    "Columns": "Columnas",
    "Classes": "Clases",
    "To decide when to stop": "Para decidir cuándo parar",
    "Set aside": "Apartado",
    "Size of each piece": "Tamaño del trozo",
    "To learn from": "Para aprender",
    "Error": "Error",
}
