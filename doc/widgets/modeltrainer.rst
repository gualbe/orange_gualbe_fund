.. _model trainer:

Model Trainer
=============

.. container:: lang-en

   **Trains a model with your data**, and tells you whether it was worth it. What comes out is a new
   version that works in all the other widgets and is kept in :ref:`model registry`.

   **Inputs**: **Data**; and, optionally, **Validation Data**, to decide when to stop with rows of
   your choice; **Foundation Model**, the one to start from; and **Model Design**, from
   :ref:`model designer`.

   **Outputs**: **Foundation Model**, the new version; **Held-out Data**, the rows it has not seen; and
   **Training History**, the curve as a table.

   **Three ways of training.** *Small adjustments (LoRA)* adds a few numbers to a downloaded model and
   learns only those: the usual choice. *Only the output* changes its last layers. *From scratch*
   trains a network of your own; it will not match the downloaded ones. The one for tables learns
   from invented tables and does not use yours, except to measure it at the end; the one for
   series learns from invented series and from yours; the one for images learns from yours, with
   their labels.

   **What can be adjusted.** TabICLv2, Chronos-2, DINOv2, DINOv3 and the image models of timm. Not
   Chronos-3, because its authors have not published how; nor TabPFN, because of its licence; nor,
   for now, SigLIP, TimesFM and TabFM. The restrictions of a licence are inherited by the version
   made from it.

   **The data are divided in three.** It learns from one part; with the second it decides when to
   stop; and the third is set aside and only used at the end, to measure. With a group column,
   each group goes to one part only, and identical rows always go together, also when they have the
   same gaps. Rows with infinite values have to be corrected or removed first. In series, the parts are in
   order of time: the last steps are the ones set aside.

   **While it trains** you see two curves: what it learns from, and the validation, which is the one
   that matters. When the validation stops improving, the training stops and keeps the best point. The
   time left is worked out from the steps already done.

   **Pause, and go on.** *Pause* saves the point and stops. If you close Orange, or the power goes
   off, it goes on from the last saved point, at most a minute before. The result is the same as
   without stopping, down to the last decimal, on the processor and on the graphics card of a Mac,
   if you go on with the same one. NVIDIA cards have not been tested. To go on, use the same data and settings; if you change them it is another
   training, and the paused one stays in the *Unfinished* tab, from where you can recover its settings or
   delete it. *Finish now* keeps the best so far.

   **The result** compares, with the rows set aside, the new model, the one before adjusting it and a
   simple reference. If adjusting does not improve it, it says so; and if the validation did not
   improve at any point, no version is saved.

   **Do not measure a model with what it learnt from.** It would seem better than it is. That is why
   Foundation Evaluation, Learner and Forecaster recognise the rows a version has already seen, even
   if they are in another order or there are more columns, and warn you or refuse. For a
   correct measurement, use **Held-out Data**. In Test & Score, adjusted versions fail with the data
   they learnt from: that is deliberate. To recognise the rows, a mark of each one is kept, from
   which they cannot be rebuilt; an exported file carries an even coarser one.

   **What it cannot recognise.** If the data are normalised or transformed before they arrive, their
   numbers are others and the rows are not recognised, not even on the computer where the model was
   trained: set the rows aside before transforming them. And a version imported from a file only
   notices when the rows it has seen are a good part of the total: in our tests, half of 50, 30 %
   of 200 or 20 % of 1,000. Fewer, mixed with new ones, can go through without a warning; 10 out of 50
   almost always do. No warning does not prove that the rows are new.

   **Memory.** A training can use up to 40 % of the memory of the computer. If it does not fit, you are
   told before starting. Up to two trainings can run at a time.

.. container:: lang-es

   **Entrena un modelo con tus datos**, y te dice si ha merecido la pena. Lo que sale es una versión
   nueva que funciona en todos los demás widgets y se guarda en :ref:`model registry`.

   **Entradas**: **Data**; y, si quieres, **Validation Data**, para decidir cuándo parar con las filas
   que tú elijas; **Foundation Model**, aquel del que se parte; y **Model Design**, de
   :ref:`model designer`.

   **Salidas**: **Foundation Model**, la versión nueva; **Held-out Data**, las filas que no ha visto; y
   **Training History**, la curva como tabla.

   **Tres formas de entrenar.** *Pequeños ajustes (LoRA)* añade unos pocos números a un modelo
   descargado y aprende solo esos: lo habitual. *Solo la salida* cambia sus últimas capas. *Desde
   cero* entrena una red tuya; no igualará a los descargados. La de tablas aprende de tablas
   inventadas y no usa las tuyas, salvo para medirla al final; la de series aprende de series
   inventadas y de las tuyas; la de imágenes aprende de las tuyas, con sus etiquetas.

   **Qué se puede ajustar.** TabICLv2, Chronos-2, DINOv2, DINOv3 y los modelos de imágenes de timm.
   No Chronos-3, porque sus autores no han publicado cómo; ni TabPFN, por su licencia; ni, por
   ahora, SigLIP, TimesFM y TabFM. Las restricciones de una licencia las hereda la versión que sale
   de ese modelo.

   **Los datos se reparten en tres.** De una parte aprende; con la segunda decide cuándo parar; y la
   tercera se aparta y solo se usa al final, para medir. Con una columna de grupo, cada grupo va a una
   sola parte, y las filas idénticas van siempre juntas, también si tienen los mismos huecos. Las que
   tengan valores infinitos hay que corregirlas o quitarlas antes. En las series, las partes van por orden de
   tiempo: lo que se aparta son los últimos pasos.

   **Mientras entrena** ves dos curvas: aquello de lo que aprende, y la validación, que es la que
   importa. Cuando la validación deja de mejorar, el entrenamiento para y se queda con el mejor
   punto. El tiempo que queda se calcula con los pasos que ya se han dado.

   **Pausar y seguir.** *Pausa* guarda el punto y para. Si cierras Orange, o se va la luz, sigue
   desde el último punto guardado, como mucho un minuto antes. El resultado es el mismo que sin
   parar, hasta el último decimal, en el procesador y en la tarjeta gráfica de un Mac, si sigues con
   el mismo. Las tarjetas de NVIDIA no se han probado. Para seguir hay que usar los mismos datos y ajustes; si los cambias es otro entrenamiento, y el que está
   en pausa sigue en la pestaña *Sin acabar*, desde la que puedes recuperar sus ajustes o borrarlo.
   *Terminar ya* se queda con lo mejor que haya.

   **El resultado** compara, con las filas apartadas, el modelo nuevo, el de antes de ajustarlo y una
   referencia sencilla. Si ajustarlo no lo mejora, se dice; y si la validación no ha mejorado en
   ningún momento, no se guarda ninguna versión.

   **No midas un modelo con lo que ha aprendido.** Parecería mejor de lo que es. Por eso Foundation
   Evaluation, Learner y Forecaster reconocen las filas que una versión ya ha visto, aunque estén en
   otro orden o haya más columnas, y avisan o se niegan. Para medirla bien, usa **Held-out Data**.
   En Test & Score, las versiones ajustadas fallan con los datos de los que aprendieron: es a
   propósito. Para reconocer las filas se guarda una marca de cada una, con la que no se pueden
   reconstruir; un fichero exportado lleva otra todavía menos precisa.

   **Lo que no puede reconocer.** Si los datos se normalizan o se transforman antes de llegar, sus
   números son otros y las filas no se reconocen, tampoco en el equipo donde se entrenó el modelo:
   aparta las filas antes de transformarlas. Y una versión importada de un fichero solo se da cuenta
   cuando las que ha visto son una buena parte del total: en nuestras pruebas, la mitad de 50, el 30 %
   de 200 o el 20 % de 1.000. Si son menos y van mezcladas con otras nuevas, pueden pasar sin aviso; 10
   de 50 pasan casi siempre. Que no avise no demuestra que las filas sean nuevas.

   **Memoria.** Un entrenamiento puede usar hasta el 40 % de la memoria del ordenador. Si no cabe, se
   avisa antes de empezar. Puede haber hasta dos entrenamientos a la vez.
