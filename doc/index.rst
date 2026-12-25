orange_gualbe_fund
==================

.. container:: lang-en

   **Foundation Models** add-on for Orange Data Mining: use models that others have already
   trained with huge amounts of data, for your tables, time series and images, without writing
   code and without sending your data anywhere.

   - **Model Explorer** shows the available models, what they are for, how big they are and
     under which terms, and downloads and tries them.
   - **Foundation Learner** classifies or predicts values, from tables or images, and works in
     Test & Score and Predictions.
   - **Foundation Forecaster** forecasts time series and draws their uncertainty.
   - **Foundation Embeddings** turns images into numbers and places them on a map.
   - **Model Designer** draws a model of your own, or decides how to adjust a downloaded one.
   - **Model Trainer** trains it with your data, can be paused and resumed, and says whether it was
     worth it.
   - **Model Registry** keeps the models you have and their versions: compare them, go back,
     export them and free space.
   - **Foundation Evaluation** measures them with your data, next to simple references.

   **The engine.** These models need libraries that Orange does not include. The add-on installs
   them apart, in its own folder, when you press **Install**: about 230 MB to download and 0.9 GB
   on disk. Your Orange is not changed, and you can repair or delete the engine from Model
   Explorer. It needs Python 3.11 or 3.12 and, on a Mac, Apple Silicon and macOS 14 or later. There
   is also an engine for 64-bit (x86) Windows and Linux, but it has not been tested there yet.

   **When it uses the network.** Only when you press a button that says so: to install the
   engine, download a model, look inside one that is not downloaded, or search. Opening a saved
   workflow downloads nothing. Your data never leave this computer.

   Every widget has a language selector (English / Español) in its status bar; this help follows
   it, and also has its own buttons at the top of each page.

   **Manual.** A guide with ten step-by-step exercises, in Spanish, on the web, in PDF and in Word:
   https://gualbe.github.io/orange_gualbe_fund/

.. container:: lang-es

   Add-on **Foundation Models** para Orange Data Mining: usa modelos que otros ya han entrenado
   con enormes cantidades de datos, para tus tablas, series temporales e imágenes, sin escribir
   código y sin enviar tus datos a ninguna parte.

   - **Model Explorer** enseña los modelos que hay, para qué sirven, cuánto ocupan y con qué
     condiciones, y los descarga y los prueba.
   - **Foundation Learner** clasifica o predice valores, con tablas o imágenes, y funciona en
     Test & Score y Predictions.
   - **Foundation Forecaster** pronostica series temporales y dibuja su incertidumbre.
   - **Foundation Embeddings** convierte imágenes en números y las coloca en un mapa.
   - **Model Designer** dibuja un modelo propio, o decide cómo se ajusta uno descargado.
   - **Model Trainer** lo entrena con tus datos, se puede pausar y seguir, y dice si ha merecido la
     pena.
   - **Model Registry** guarda los modelos que tienes y sus versiones: se comparan, se vuelve atrás,
     se exportan y se libera espacio.
   - **Foundation Evaluation** los mide con tus datos, junto a referencias sencillas.

   **El motor.** Estos modelos necesitan bibliotecas que Orange no trae. El add-on las instala
   aparte, en su propia carpeta, cuando pulsas **Instalar**: unos 230 MB de descarga y 0,9 GB en
   el disco. Tu Orange no cambia, y el motor se puede reparar o borrar desde Model Explorer.
   Necesita Python 3.11 o 3.12 y, en Mac, Apple Silicon y macOS 14 o posterior. También hay motor
   para Windows y Linux de 64 bits (x86), pero allí todavía no se ha probado.

   **Cuándo usa la red.** Solo al pulsar un botón que lo dice: para instalar el motor, descargar
   un modelo, mirar por dentro uno sin descargar o buscar. Abrir un flujo guardado no descarga
   nada. Tus datos no salen de este ordenador.

   Cada widget tiene un selector de idioma (English / Español) en su barra de estado; esta ayuda
   lo sigue, y además tiene sus propios botones arriba de cada página.

   **Manual.** Una guía con diez ejercicios paso a paso, en la web, en PDF y en Word:
   https://gualbe.github.io/orange_gualbe_fund/

.. toctree::
   :maxdepth: 1
   :caption: Widgets

   widgets/modelexplorer
   widgets/foundationlearner
   widgets/foundationforecaster
   widgets/foundationembeddings
   widgets/modeldesigner
   widgets/modeltrainer
   widgets/modelregistry
   widgets/foundationevaluation

.. toctree::
   :maxdepth: 1
   :caption: About / Acerca de

   licencia
