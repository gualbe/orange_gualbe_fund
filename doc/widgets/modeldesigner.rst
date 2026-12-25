.. _model designer:

Model Designer
==============

.. container:: lang-en

   **Draws the model you want to train**, before spending any time on it. It only makes the design:
   :ref:`model trainer` trains it. The engine is not needed here.

   **Inputs** (both optional): **Foundation Model**, to adjust that one; and **Data**, to propose what
   suits them, warn if the design does not, and estimate the time with their size.

   **Output**: **Model Design**, for Model Trainer.

   **Templates.** Four networks of your own, small versions of families that are known to work: for
   tables, for series, and two for images, convolutional and transformer. The fifth template starts
   from a downloaded model. With few data that is almost always the best choice: a model of your own
   will not match the downloaded ones, which learnt from millions of examples. It is useful for
   learning, for research, and for images very different from ordinary photos.

   **The diagram** goes from the input to the output. Each box says what that part does and how much
   of the model it takes, and its numbers are changed right there:

   - *Width*: how many numbers describe each piece. More width can learn more, but it needs more
     data and more memory.
   - *Layers*, or *blocks per stage*: how many times the same step is repeated.
   - *Attention heads*: how many comparisons are made at once. The width has to be a multiple.
   - *Side of the image* and *of a piece*: what the network sees of each image. Images are resized to
     that side.

   *Mini*, *Small* and *Medium* are combinations that have been tried. If something does not add up,
   it is said in red and the design is not sent.

   **Adjusting a downloaded model.** *Small adjustments (LoRA)* adds a few numbers next to its
   layers and learns only those; a larger size can learn more, and also memorise more. *Only the
   output* changes its last layers. If a model cannot be adjusted, the widget says why.

   **Memory and time** are estimates. The time was measured on one computer; as soon as you train a
   model, it is corrected with what yours takes. The memory is an upper limit.

.. container:: lang-es

   **Dibuja el modelo que quieres entrenar**, antes de gastar tiempo en ello. Solo hace el diseño:
   lo entrena :ref:`model trainer`. Aquí no hace falta el motor.

   **Entradas** (las dos opcionales): **Foundation Model**, para ajustar ese; y **Data**, para proponer
   lo que les va, avisar si el diseño no les vale y calcular el tiempo con su tamaño.

   **Salida**: **Model Design**, para Model Trainer.

   **Plantillas.** Cuatro redes propias, versiones pequeñas de familias que se sabe que funcionan:
   para tablas, para series, y dos para imágenes, convolucional y transformer. La quinta plantilla
   parte de un modelo descargado. Con pocos datos es casi siempre la mejor opción: un modelo propio
   no igualará a los descargados, que han aprendido de millones de ejemplos. Sirve para aprender,
   para investigar y para imágenes muy distintas de las fotos corrientes.

   **El diagrama** va de la entrada a la salida. Cada recuadro dice qué hace esa parte y cuánto del
   modelo ocupa, y sus números se cambian ahí mismo:

   - *Anchura*: con cuántos números se describe cada trozo. Con más se puede aprender más, pero hacen
     falta más datos y más memoria.
   - *Capas*, o *bloques por etapa*: cuántas veces se repite el mismo paso.
   - *Cabezas de atención*: cuántas comparaciones se hacen a la vez. La anchura tiene que ser un
     múltiplo.
   - *Lado de la imagen* y *del trozo*: lo que ve la red de cada imagen. Las imágenes se llevan a ese
     tamaño.

   *Mini*, *Pequeño* y *Mediano* son combinaciones probadas. Si algo no cuadra, se dice en rojo y el
   diseño no se envía.

   **Ajustar un modelo descargado.** *Pequeños ajustes (LoRA)* añade unos pocos números junto a sus
   capas y aprende solo esos; con un tamaño mayor puede aprender más, y también memorizar más. *Solo
   la salida* cambia sus últimas capas. Si un modelo no se puede ajustar, el widget dice por qué.

   **La memoria y el tiempo** son estimaciones. El tiempo se midió en un ordenador; en cuanto entrenas
   un modelo, se corrige con lo que tarda el tuyo. La memoria es un máximo.
