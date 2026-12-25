.. _foundation evaluation:

Foundation Evaluation
=====================

.. container:: lang-en

   **Is this model better than something simple, with my data?** Measures one or several models, always
   next to simple references, and says how sure the answer is.

   **Inputs**: **Data**, a table with a target, images with their class, or time series; and
   **Foundation Model**, one or several, from :ref:`model explorer` or :ref:`model registry`. With
   none connected, it is chosen in the widget.

   **Outputs**: **Evaluation Results**, for Confusion Matrix, ROC Analysis, Calibration Plot and the
   other Evaluate widgets of Orange (not for time series); and **Scores**, a table with the
   figures.

   **It does not start on its own.** It first says about how long it will take. **Stop** keeps what is
   done and **Continue** does not repeat it. Adding another model computes only that one.

   **How the data is divided.** In tables and images, each part is predicted by a model that learns
   from the others, and everything is repeated with another division. If several rows are of the same
   patient, shop or machine, choose that column in *Keep together*: otherwise the model may
   recognise the patient instead of learning. In time series, each one is cut at several points
   (*origins*) and the next steps are forecast, without seeing what comes after. All the models and
   references get the same cuts, and nothing is learned from the rows to predict.

   **Each figure is an average.** In tables and images, each measure is computed in each cut, and the
   figure is the average of the cuts; in series, the average of the series. Test & Score instead puts
   the rows of all the parts together before computing the RMSE and the R², so its figures are not the same
   even with the same predictions: with *housing* and TabICLv2, the RMSE is 2.718 here and 2.755
   there. Compare models within the same widget.

   **References.** Tables: always the most frequent class (or the mean), a logistic or linear
   regression, and CatBoost (or the boosted trees of scikit-learn, if CatBoost is not installed).
   Images: the same ones, on the image reduced to 8 × 8 pixels. Series: repeating the last value,
   repeating the last cycle if it is clearly seen (otherwise, the last value), and exponential
   smoothing. The smoothing also tries the cycles of the calendar (seven days, twelve months…) when
   they are weak, and keeps one only if it is worth it: a poor reference would flatter the model.

   **How sure it is.** Two averages are never equal, and a small difference may be chance. The
   table of improvements gives the difference with its 95% interval and a *p* value: the lower it is,
   the harder it is to explain by chance. In tables, the test takes into account that the cuts share
   rows (Nadeau and Bengio); in series, each series counts once. With several comparisons, the *p*
   values are corrected (Holm). With fewer than 5 cuts or 8 series no *p* value is given: it is not
   enough to conclude.

   **Charts.** *Is it as sure as it says?* compares how sure the model was with how often it was right; in
   regression and series, whether its intervals contain what they should. If a model does not give
   intervals, it is said. For series there is also the error at each step ahead.

   **A failure is not a zero.** A model that fails is shown apart, with its cause and without
   figures, and does not stop the others. If it fails in one cut, it is left out of the averages:
   with fewer cuts than the others it would not be comparable.

   **Beware of public data.** The widget says what each model was trained on. If your data was
   already there, the model does better here than it would with new data.

   **Versions that have already seen the rows.** If a version was adjusted with some of these rows,
   series or images, it is said next to its figures, it does not count as an improvement and the
   evaluation cannot be saved in it. Use the *Held-out Data* of :ref:`model trainer`.

   **Saving and repeating.** *Save this evaluation in the model* notes the figures, the reference, how
   the data was divided and the libraries; never your data, its column names or its path. In a version
   of your own, it can then be marked as validated. With the same data connected, *Repeat the last one
   saved* computes it again and says whether it gives the same. A difference below one part in a thousand
   counts as the same, or what two rows change in measures that count hits: the processor and the
   graphics card do not round alike. If the data is different, it says so and computes nothing.

.. container:: lang-es

   **¿Es mejor este modelo que algo sencillo, con mis datos?** Mide uno o varios modelos, siempre junto a
   referencias sencillas, y dice con qué seguridad.

   **Entradas**: **Data**, una tabla con un objetivo, imágenes con su clase o series temporales; y
   **Foundation Model**, uno o varios, de :ref:`model explorer` o :ref:`model registry`. Si no se
   conecta ninguno, se elige en el widget.

   **Salidas**: **Evaluation Results**, para Confusion Matrix, ROC Analysis, Calibration Plot y los
   demás widgets Evaluate de Orange (no con series temporales); y **Scores**, una tabla con las
   cifras.

   **No empieza solo.** Antes dice cuánto tardará, más o menos. **Parar** conserva lo hecho y **Seguir** no
   lo repite. Al añadir otro modelo solo se calcula ese.

   **Cómo se dividen los datos.** En tablas e imágenes, cada parte la predice un modelo que aprende
   de las demás, y todo se repite con otra división. Si varias filas son del mismo paciente, tienda o
   máquina, elige esa columna en *Sin separar*: si no, el modelo puede reconocer al paciente en vez de
   aprender. En series temporales, cada una se corta en varios puntos (*orígenes*) y se
   pronostican los pasos siguientes, sin ver lo que viene después. Todos los modelos y referencias
   reciben los mismos cortes, y no se aprende nada de las filas que hay que predecir.

   **Cada cifra es una media.** En tablas e imágenes, cada medida se calcula en cada corte, y la cifra
   es la media de los cortes; en series, la media de las series. Test & Score, en cambio, junta las
   filas de todas las partes antes de calcular el RMSE y el R², así que sus cifras no coinciden aunque
   las predicciones sean las mismas: con *housing* y TabICLv2, el RMSE es 2,718 aquí y 2,755 allí.
   Compara los modelos dentro del mismo widget.

   **Referencias.** Tablas: siempre la clase más frecuente (o la media), una regresión logística o
   lineal, y CatBoost (o los árboles potenciados de scikit-learn, si CatBoost no está instalado).
   Imágenes: las mismas, sobre la imagen reducida a 8 × 8 píxeles. Series: repetir el último valor,
   repetir el último ciclo si se ve con claridad (si no, el último valor), y suavizado exponencial. El
   suavizado prueba además los ciclos del calendario (siete días, doce meses…) cuando son débiles, y se
   queda con uno solo si compensa: una referencia floja favorecería al modelo.

   **Con qué seguridad.** Dos medias nunca son iguales, y una diferencia pequeña puede ser azar. La
   tabla de mejoras da la diferencia con su intervalo del 95 % y un valor *p*: cuanto más bajo, más
   difícil es explicarla por azar. En tablas, la prueba tiene en cuenta que los cortes comparten
   filas (Nadeau y Bengio); en series, cada serie cuenta una vez. Con varias comparaciones, los
   valores *p* se corrigen (Holm). Con menos de 5 cortes o de 8 series no se da un valor *p*: no
   basta para concluir.

   **Gráficos.** *¿Acierta tanto como dice?* compara lo seguro que estaba el modelo con las veces que
   acertó; en regresión y series, si sus intervalos contienen lo que deben. Si un modelo no da
   intervalos, se dice. En series está además el error en cada paso.

   **Un fallo no es un cero.** Un modelo que falla se enseña aparte, con su causa y sin cifras, y no
   para a los demás. Si falla en un corte, se queda fuera de las medias: con menos cortes que los
   demás no sería comparable.

   **Cuidado con los datos públicos.** El widget dice con qué se entrenó cada modelo. Si tus datos ya
   estaban ahí, el modelo queda aquí mejor de lo que quedaría con datos nuevos.

   **Versiones que ya han visto las filas.** Si una versión se ajustó con algunas de estas filas,
   series o imágenes, se dice junto a sus cifras, no cuenta como mejora y no se puede guardar en ella
   la evaluación. Usa los *Held-out Data* de :ref:`model trainer`.

   **Guardar y repetir.** *Guardar esta evaluación en el modelo* apunta las cifras, la referencia, cómo
   se dividieron los datos y las bibliotecas; nunca tus datos, los nombres de sus columnas ni su ruta.
   En una versión propia, después se puede marcar como validada. Con los mismos datos conectados,
   *Repetir la última guardada* la vuelve a calcular y dice si sale lo mismo. Cuenta como lo mismo
   una diferencia menor que una parte en mil, o lo que cambian dos filas en las medidas que cuentan
   aciertos: el procesador y la tarjeta gráfica no redondean igual. Si los datos son otros, lo dice y
   no calcula nada.
