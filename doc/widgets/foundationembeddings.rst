.. _foundation embeddings:

Foundation Embeddings
=====================

.. container:: lang-en

   **Which images are alike?** Turns each image into a row of numbers with a pretrained model, and
   places them on a map where the alike are close. With those numbers, any widget in Orange can
   classify, group or compare images.

   **Inputs**: **Data** (optional), a table with a column of images, such as that of Import Images
   of Image Analytics, which is not needed; and **Foundation Model** (optional), from
   :ref:`model explorer`.

   **Outputs**: **Embeddings**, the data with one column per number; **Selected Data**, the images
   chosen on the map; and **Skipped Images**, those that could not be read, with the reason.

   **Choose a folder** if you have no table: all the images inside are taken and, if there are
   subfolders, each one is a class. The images are not copied and never leave your computer. The
   workflow saves the name of the folder, not its full path. On another computer you will have to
   choose it again, unless it is next to the workflow, inside the same folder.

   **The map.** *Quick (PCA)* tells how much of the differences fits on the plane; if it is
   little, two close images may not be alike. *By groups (t-SNE)* shows better who is next to
   whom, but the distance between far groups means nothing. Where there is no room for a
   thumbnail there is a dot: use the wheel to zoom and see it. Click or drag to select; with Shift
   you add, and with Ctrl (Cmd on a Mac) you add or remove. The selection is not saved.

   **Do the numbers separate the classes?** The text below tells how often the most alike image is
   of the same class, next to what would happen at random. With more than 2,000 images it is
   measured on 2,000 of them.

   **Formats**: JPEG, PNG, GIF, BMP, TIFF, WebP and HEIC. To learn from the images directly,
   you can also connect them to :ref:`foundation learner`.

.. container:: lang-es

   **¿Qué imágenes se parecen?** Convierte cada imagen en una fila de números con un modelo ya
   entrenado, y las coloca en un mapa donde las parecidas quedan cerca. Con esos números, cualquier
   widget de Orange puede clasificar, agrupar o comparar imágenes.

   **Entradas**: **Data** (opcional), una tabla con una columna de imágenes, como la de Import
   Images de Image Analytics, que no hace falta tener; y **Foundation Model** (opcional), de
   :ref:`model explorer`.

   **Salidas**: **Embeddings**, los datos con una columna por número; **Selected Data**, las
   imágenes elegidas en el mapa; y **Skipped Images**, las que no se han podido leer, con el motivo.

   **Elige una carpeta** si no tienes una tabla: se toman todas las imágenes que haya dentro y, si
   hay subcarpetas, cada una es una clase. Las imágenes no se copian ni salen de tu ordenador. El
   flujo guarda el nombre de la carpeta, no su ruta completa. En otro ordenador tendrás que elegirla
   de nuevo, salvo que esté junto al flujo, dentro de la misma carpeta.

   **El mapa.** *Rápido (PCA)* dice cuánto de las diferencias cabe en el plano; si es poco, dos
   imágenes cercanas pueden no parecerse. *Por grupos (t-SNE)* enseña mejor quién está al lado de
   quién, pero la distancia entre grupos lejanos no significa nada. Donde no cabe una miniatura hay
   un punto: amplía con la rueda para verla. Haz clic o arrastra para seleccionar; con Mayúsculas
   añades, y con Ctrl (Cmd en Mac) añades o quitas. La selección no se guarda.

   **¿Separan los números las clases?** El texto de abajo dice con qué frecuencia la imagen más
   parecida es de la misma clase, junto a lo que pasaría al azar. Con más de 2.000 imágenes se mide
   con 2.000 de ellas.

   **Formatos**: JPEG, PNG, GIF, BMP, TIFF, WebP y HEIC. Para aprender directamente de las imágenes,
   también puedes conectarlas a :ref:`foundation learner`.
