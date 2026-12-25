.. _foundation learner:

Foundation Learner
==================

.. container:: lang-en

   **Classifies or predicts values with a pretrained model**, from a table or from images. There
   is nothing to tune: the model already knows how to learn from a table it has never seen.

   **Inputs**: **Data**, with a target; and **Foundation Model** (optional), from
   :ref:`model explorer`. Without it, you choose the model here; by default, one that is free to use.

   **Outputs**: **Learner**, for Test & Score; **Model**, for Predictions and Save Model; and
   **Predictions**, the data with a prediction for each row.

   If the engine or the model is missing, the box says what will be downloaded, how much it takes
   and how much free space there is, and one button does it. Until then nothing is sent.

   **Tables.** The model reads the known rows every time it predicts. It takes missing values
   and categories as they are. It has recommended limits, such as 100 columns: if the data exceed
   them, you are told before computing.

   **Images.** The model turns each image into numbers, and a linear classifier or regression
   learns from them. Get the images with :ref:`foundation embeddings` or with Import Images. When
   learning, an image that cannot be opened is an error that says which one it is; when
   predicting, it is left without a prediction. Test & Score does not accept a table that only has
   images: give it the output of :ref:`foundation embeddings`, which has the images and their
   numbers.

   **Try it with these data.** Predicts each row with a model that has not seen it (5 parts), next
   to simple references: a linear model, and the most frequent class or the mean. The rows with
   an unknown target are predicted with all the known ones. The matrix shows which classes get
   mixed up; for values, the plot compares the prediction with the real value. For a formal
   comparison with other methods, use Test & Score.

   **Saving the model.** The file keeps a reference to the pretrained model, not its weights: on
   another computer, get it first in Model Explorer. **Careful**: a model for tables keeps the
   data it learned from inside the file. Do not share it if you cannot share the data.

   **Versions of your own.** A version adjusted in :ref:`model trainer` does not predict rows it has
   already learnt from if their target is known: it would seem better than it is. Give it the rows
   that were set aside (*Held-out Data*), or new ones.

   **Speed.** *The fastest* uses the graphics card if the model works on it and it is worth it. The model is loaded
   once, and kept for the next partitions.

.. container:: lang-es

   **Clasifica o predice valores con un modelo ya entrenado**, a partir de una tabla o de
   imágenes. No hay nada que ajustar: el modelo ya sabe aprender de una tabla que nunca ha visto.

   **Entradas**: **Data**, con objetivo; y **Foundation Model** (opcional), de
   :ref:`model explorer`. Sin él, el modelo se elige aquí; por defecto, uno de uso libre.

   **Salidas**: **Learner**, para Test & Score; **Model**, para Predictions y Save Model; y
   **Predictions**, los datos con una predicción para cada fila.

   Si falta el motor o el modelo, el recuadro dice lo que se va a descargar, lo que ocupa y el
   espacio libre, y un botón lo hace. Hasta entonces no se envía nada.

   **Tablas.** El modelo relee las filas conocidas cada vez que predice. Admite tal cual los
   valores que faltan y las categorías. Tiene límites recomendados, como 100 columnas: si los
   datos los pasan, se avisa antes de calcular.

   **Imágenes.** El modelo convierte cada imagen en números, y de ellos aprende un clasificador o
   una regresión lineal. Consigue las imágenes con :ref:`foundation embeddings` o con Import
   Images. Al aprender, una imagen que no se abre es un error que dice cuál es; al predecir, se
   queda sin predicción. Test & Score no admite una tabla que solo lleve imágenes: dale la salida de
   :ref:`foundation embeddings`, que lleva las imágenes y sus números.

   **Probarlo con estos datos.** Predice cada fila con un modelo que no la ha visto (5 partes),
   junto a referencias sencillas: un modelo lineal, y la clase más frecuente o la media. Las filas
   con objetivo desconocido se predicen con todas las conocidas. La matriz enseña qué clases se
   confunden; con valores, el gráfico compara lo predicho con lo real. Para comparar en serio con
   otros métodos, usa Test & Score.

   **Guardar el modelo.** El fichero guarda una referencia al modelo ya entrenado, no sus pesos:
   en otro ordenador, consíguelo antes en Model Explorer. **Cuidado**: un modelo de tablas lleva
   dentro del fichero los datos de los que aprendió. No lo compartas si no puedes compartir los
   datos.

   **Versiones propias.** Una versión ajustada en :ref:`model trainer` no predice filas de las que ya
   ha aprendido si se conoce su objetivo: parecería mejor de lo que es. Dale las filas que se
   apartaron (*Held-out Data*), u otras nuevas.

   **Velocidad.** *Lo más rápido* usa la tarjeta gráfica si el modelo funciona en ella. El modelo
   se carga una vez y se conserva para las siguientes particiones.
