.. _model explorer:

Model Explorer
==============

.. container:: lang-en

   **Which model can I use?** Shows pretrained models for tables, time series and images, says
   what each one costs and allows, looks inside them, downloads them and tries them with your
   data.

   **Input**: **Data** (optional), to see which models can use them and to try the downloaded
   ones.

   **Outputs**: **Foundation Model**, the chosen model, for the other widgets of this add-on; and
   **Catalogue**, a table with the models shown. A reviewed model is sent even if it is not
   downloaded yet: the widget that receives it offers to do it. One from Hugging Face is sent once
   it is downloaded; until then nothing is sent, and the other widgets use their default model. The
   line under the buttons always says which case it is.

   **To download a model and use it:**

   1. Choose it, in either of the two tabs. On the right you see how much it downloads, with the
      engine if it is missing.
   2. Press **Download and use**. If the model has terms of use, you will see them first. If the
      list of Hugging Face did not give its size, or it was much smaller than the real one, the
      widget shows it and waits for you to press again.
   3. When it finishes, the model is sent. Connect **Foundation Model** to Foundation Learner,
      Foundation Forecaster or Foundation Embeddings.

   The next time, choosing it in the list is enough: it is sent without downloading or asking
   anything.

   **Reviewed models.** The map places each model by its download size and its date. The colour
   is its licence (green, free to use; orange, research only), the shape is the kind of data, and
   the filled ones are already on this computer. Click a dot or a card to see it. The filters on
   the left leave only what you need; *Fits on my computer* is an estimate from the size of the
   model, the memory and the free space.

   There is no “best model” here: it depends on the data. That is what **Try with my data** is
   for.

   **Try with my data** appears when the model is downloaded and admits the data. Each row is
   predicted without having seen it (5 parts), with up to 2,000 rows; for time series, the end of
   each one is hidden and then forecast. The result always goes next to simple references: a
   linear model, the most frequent class or the mean, or repeating the last value. If it does not
   improve on them, it says so.

   **Look inside** draws the blocks of the model and how many parameters each one has. For a
   model that is not downloaded, only the index of its files is read. It does not download the
   model, and there is no need to press it before downloading.

   **Terms of use.** Research-only models show their terms before the first download, with a
   link to the whole text, and nothing is downloaded until you accept them. The label stays in
   every widget that uses the model. A model is recognised by the exact content of its files,
   even if it arrives in a file somebody gives you; if they have been modified, it can no longer be
   recognised, and the add-on can only show the licence that the file declares.

   **Pausing.** A download can be paused and resumed. What is already downloaded is not lost.

   **Choosing another model during a download** does not stop it: a line at the top of the panel
   says how it goes, and lets you pause it. When it finishes, it is not sent in place of the one you
   have chosen: that line says so, and **Choose it** takes you to it and sends it.

   **More in Hugging Face** searches among thousands of models published by other people. They
   have not been reviewed for this add-on: read their page. Write some words, choose a task, or
   leave both as they are to see the most downloaded of every task. Each search brings up to 100
   models of each task, and **More models**, the following ones; the network is only used when you
   press. *Usable* says whether the add-on knows how to use that family and the model offers its
   weights in a safe format, and **Only those I can use** hides the others: for tables there are
   very few. *Size* is approximate, as Hugging Face gives it in the list; the exact one appears when
   you download it or look inside. A dash means that the list does not say it. *Updated* is the last time its
   authors changed it.

   *Task* says what each model is for: some tables models only classify, others only predict values,
   and others do both. It is what their authors declare, so a model may do more than it says; those
   of the reviewed list show what has been checked. If you choose one task, the models that declare
   it as a second task are found too. Some authors do not declare everything: if a reviewed model
   does that task and is not in the results, as happens with TabPFN and regression, a line above the
   list says so and takes you to it.

   *Area* says where its authors say that a model is useful: health, biology, chemistry and
   materials, finance, energy, climate and Earth (with farming), physics and engineering, commerce,
   transport, computing, or law and documents. **General** means that it is not for one area only. It
   comes from the labels its authors wrote, the data sets they trained it with, or its family of
   models; it is never guessed from its name, and a dash means that they do not say it. It does not
   prove that the model works well there: try it with your data. Hover over it to see where it comes
   from and, if there are any, with which data sets its authors report results. The list of areas
   filters the models already fetched.

   If a model cannot be used, the panel says why instead of offering to download it: the add-on
   does not know its family yet, it has no weights in a safe format, or its authors ask you to
   request access on their page.

   No code that comes with a model is
   ever run. Hugging Face limits how many times it can be asked in a few minutes; if you reach the
   limit, the widget says how long to wait.

   **TabPFN** asks you to sign in with its authors, Prior Labs. Choose it and press **Sign in and
   download**: its own library opens your browser; create an account or sign in there and accept
   the licence, and come back to Orange. The session is kept by that library in the
   ``.cache/tabpfn`` folder of your user; this add-on neither sees nor keeps your password.

   **Engine.** Says whether the libraries that run the models are installed and how much they
   take. **Check and repair** reviews their files and downloads again only what is wrong;
   **Delete** removes them, and leaves the models.

.. container:: lang-es

   **¿Qué modelo puedo usar?** Enseña modelos ya entrenados para tablas, series temporales e
   imágenes, dice lo que ocupa y permite cada uno, los mira por dentro, los descarga y los prueba
   con tus datos.

   **Entrada**: **Data** (opcional), para ver qué modelos los admiten y probar los descargados.

   **Salidas**: **Foundation Model**, el modelo elegido, para los demás widgets de este add-on; y
   **Catalogue**, una tabla con los modelos que se ven. Un modelo revisado se envía aunque no
   esté descargado: el widget que lo recibe se ofrece a hacerlo. Uno de Hugging Face se envía
   cuando está descargado; hasta entonces no se envía nada, y los demás widgets usan su modelo por
   defecto. La línea que hay debajo de los botones dice siempre en qué caso estás.

   **Para descargar un modelo y usarlo:**

   1. Elígelo, en cualquiera de las dos pestañas. A la derecha ves cuánto descarga, con el motor si
      falta.
   2. Pulsa **Descargar y usar**. Si el modelo tiene condiciones de uso, las verás antes. Si la
      lista de Hugging Face no decía su tamaño, o era mucho menor que el de verdad, el widget te lo
      enseña y espera a que vuelvas a pulsar.
   3. Al terminar, el modelo se envía. Conecta **Foundation Model** a Foundation Learner, Foundation
      Forecaster o Foundation Embeddings.

   La próxima vez basta con elegirlo en la lista: se envía sin descargar ni preguntar nada.

   **Modelos revisados.** El mapa coloca cada modelo por el tamaño de su descarga y su fecha. El
   color es la licencia (verde, uso libre; naranja, solo investigación), la forma es el tipo de
   datos, y los rellenos ya están en este ordenador. Pulsa un punto o una ficha para verlo. Los
   filtros de la izquierda dejan solo lo que necesitas; *Cabe en mi ordenador* es una estimación a
   partir del tamaño del modelo, la memoria y el espacio libre.

   Aquí no hay un «mejor modelo»: depende de los datos. Para eso está **Probar con mis datos**.

   **Probar con mis datos** aparece cuando el modelo está descargado y admite los datos. Cada
   fila se predice sin haberla visto (5 partes), con hasta 2.000 filas; en las series, se esconde
   el final de cada una y se pronostica. El resultado va siempre junto a referencias sencillas: un
   modelo lineal, la clase más frecuente o la media, o repetir el último valor. Si no las mejora,
   lo dice.

   **Mirar por dentro** dibuja los bloques del modelo y cuántos parámetros tiene cada uno. De un
   modelo sin descargar solo se lee el índice de sus ficheros. No descarga el modelo, y no hace
   falta pulsarlo antes de descargar.

   **Condiciones de uso.** Los modelos solo para investigación enseñan sus condiciones antes de la
   primera descarga, con un enlace al texto completo, y no se descarga nada hasta que las aceptas.
   La etiqueta sigue a la vista en todos los widgets que usan el modelo. Un modelo se reconoce por
   el contenido exacto de sus ficheros, aunque llegue en un archivo que te pase alguien; si los
   han modificado ya no se puede reconocer, y el add-on solo puede enseñar la licencia que el
   archivo declara.

   **Pausa.** Una descarga se puede parar y reanudar. Lo ya descargado no se pierde.

   **Elegir otro modelo durante una descarga** no la detiene: una línea en lo alto del panel dice
   cómo va y permite pausarla. Al terminar no se envía en lugar del que tienes elegido: esa línea lo
   dice, y **Elegirlo** te lleva a él y lo envía.

   **Más en Hugging Face** busca entre miles de modelos que publican otras personas. No están
   revisados para este add-on: lee su página. Escribe unas palabras, elige una tarea, o déjalo todo
   como está para ver los más descargados de todas las tareas. Cada búsqueda trae hasta 100 modelos
   de cada tarea, y **Más modelos**, los siguientes; la red solo se usa cuando pulsas. *Usable*
   dice si el add-on sabe usar esa familia y el modelo ofrece sus pesos en un formato seguro,
   y **Solo los que puedo usar** esconde los demás: para tablas hay muy pocos. *Tamaño* es
   aproximado, el que da Hugging Face en la lista; el exacto sale al descargarlo o al mirarlo por dentro. Un guion
   quiere decir que la lista no lo dice. *Actualizado* es la última vez que sus autores lo
   cambiaron.

   *Tarea* dice para qué vale cada modelo: de los de tablas, unos solo clasifican, otros solo
   predicen valores y otros hacen las dos cosas. Es lo que declaran sus autores, así que un modelo
   puede hacer más de lo que dice; los de la lista revisada enseñan lo comprobado. Si eliges una
   tarea, salen también los modelos que la declaran como segunda. Algunos autores no lo declaran
   todo: si un modelo revisado hace esa tarea y no está en los resultados, como pasa con TabPFN y la
   regresión, una línea encima de la lista lo dice y te lleva a él.

   *Área* dice dónde afirman sus autores que un modelo es útil: salud, biología, química y materiales,
   finanzas, energía, clima y Tierra (con agricultura), física e ingeniería, comercio, transporte,
   informática, o derecho y documentos. **General** quiere decir que no es para una sola área. Sale
   de las etiquetas que escriben sus autores, de los conjuntos con los que lo entrenaron o de su
   familia de modelos; nunca se deduce del nombre, y un guion quiere decir que no lo dicen. No
   demuestra que el modelo funcione bien ahí: pruébalo con tus datos. Al pasar el ratón se ve de dónde
   sale y, si los hay, con qué conjuntos publican resultados sus autores. La lista de áreas filtra los
   modelos ya traídos.

   Si un modelo no se puede usar, el panel dice por qué en vez de ofrecer su descarga: el add-on
   todavía no conoce su familia, no tiene pesos en un formato seguro, o sus autores piden solicitar
   acceso en su página.

   Nunca se ejecuta código que venga con un modelo. Hugging Face limita
   cuántas veces se le puede preguntar en unos minutos; si llegas al límite, el widget dice cuánto
   hay que esperar.

   **TabPFN** pide iniciar sesión con sus autores, Prior Labs. Elígelo y pulsa **Iniciar sesión y
   descargar**: su propia biblioteca abre tu navegador; crea allí una cuenta o inicia sesión,
   acepta la licencia y vuelve a Orange. La sesión la guarda esa biblioteca en la carpeta
   ``.cache/tabpfn`` de tu usuario; este add-on ni ve ni guarda tu contraseña.

   **Motor.** Dice si están instaladas las bibliotecas que hacen funcionar los modelos y cuánto
   ocupan. **Comprobar y reparar** revisa sus ficheros y descarga de nuevo solo lo que esté mal;
   **Borrar** las quita y deja los modelos.
