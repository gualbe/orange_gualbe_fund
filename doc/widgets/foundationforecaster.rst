.. _foundation forecaster:

Foundation Forecaster
=====================

.. container:: lang-en

   **What comes next?** Forecasts one or many time series with a pretrained model, and draws how
   sure it is. The model is not fitted: it has already seen many thousands of series.

   **Inputs**: **Time series**, a table (or a series from Orange3-Timeseries); **Future
   covariates** (optional), what is already known about the future; and **Foundation Model**
   (optional), from :ref:`model explorer`.

   **Outputs**: **Forecast**, a table with one row per step and, for each column, the forecast and
   the ends of its interval; and **Time series model**, for Model Evaluation of
   Orange3-Timeseries, if you have it. This widget does not need that add-on.

   **Series.** The time is taken from the column of dates. If the rows are not in order they are
   sorted, and missing dates are left as gaps; either way, you are told. Without a column of
   time, each row is a step. If at least two weeks of daily data have no Saturday or Sunday, as in
   the stock market, the series is taken as Monday to Friday: weekends are neither gaps nor
   forecast, and holidays are gaps. *One series for each* separates several series in the same table, such as
   shops or sensors; if the dates repeat, the widget looks for the column that separates them.
   Rows without a value in that column are left out, and you are told how many. The series may have
   different lengths, and each one is forecast on its own.

   **Covariates** are columns that help, such as the price or the temperature. The model always
   sees their past. If you also know their future, give it in *Future covariates*, or leave
   those rows at the end of the table with the target empty. The rows are matched by date, not by
   order. A covariate that lacks any value in the steps ahead is used only for its past.

   **The fan.** The line is the forecast; the light band is the chosen interval and the dark one,
   that of 50%. Move and zoom the chart with the mouse.

   **Try it with the end of the series** hides the last steps, forecasts them and draws them in
   orange over what happened. The table compares the error with that of repeating the last value,
   or the last cycle. The *relative error (MASE)* is measured against the usual change from one
   step to the next: below 1, it errs less than that change. It is a single test, with one cut.

   **Versions of your own.** If a version adjusted in :ref:`model trainer` has already seen the end of
   these series, it is said: how well it does there proves nothing. The steps that come after are
   a fair test.

.. container:: lang-es

   **¿Qué viene después?** Pronostica una o muchas series temporales con un modelo ya entrenado, y
   dibuja lo seguro que está. El modelo no se ajusta: ya ha visto muchos miles de series.

   **Entradas**: **Time series**, una tabla (o una serie de Orange3-Timeseries); **Future
   covariates** (opcional), lo que ya se sabe del futuro; y **Foundation Model** (opcional), de
   :ref:`model explorer`.

   **Salidas**: **Forecast**, una tabla con una fila por paso y, para cada columna, el pronóstico y
   los extremos de su intervalo; y **Time series model**, para Model Evaluation de
   Orange3-Timeseries, si lo tienes. Este widget no necesita ese add-on.

   **Series.** El tiempo sale de la columna de fechas. Si las filas no están en orden se ordenan,
   y las fechas que faltan quedan como huecos; en los dos casos se avisa. Sin columna de tiempo,
   cada fila es un paso. Si en dos semanas o más de datos diarios no hay ningún sábado ni domingo,
   como en la bolsa, la serie se toma como de lunes a viernes: los fines de semana ni son huecos ni
   se pronostican, y los festivos son huecos. *Una serie por cada* separa varias series de la misma tabla, como tiendas
   o sensores; si las fechas se repiten, el widget busca la columna que las
   separa. Las filas sin valor en esa columna se dejan fuera, y se dice cuántas son. Las series
   pueden tener distinta largura, y cada una se pronostica por separado.

   **Covariables** son columnas que ayudan, como el precio o la temperatura. El modelo ve siempre
   su pasado. Si además conoces su futuro, dalo en *Future covariates*, o deja esas filas al final
   de la tabla con el objetivo vacío. Las filas se casan por la fecha, no por el orden. De una
   covariable a la que le falte algún valor en los pasos siguientes solo se usa el pasado.

   **El abanico.** La línea es el pronóstico; la banda clara es el intervalo elegido y la oscura,
   el del 50 %. El gráfico se mueve y se amplía con el ratón.

   **Probarlo con el final de las series** esconde los últimos pasos, los pronostica y los dibuja
   en naranja sobre lo que pasó. La tabla compara el error con el de repetir el último valor, o el
   último ciclo. El *error relativo (MASE)* se mide frente al cambio habitual de un paso al
   siguiente: por debajo de 1, se equivoca menos que ese cambio. Es una sola prueba, con un corte.

   **Versiones propias.** Si una versión ajustada en :ref:`model trainer` ya ha visto el final de estas
   series, se dice: lo que acierte ahí no demuestra nada. Los pasos que vengan después sí valen.
