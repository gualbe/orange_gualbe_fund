# Cambios

Cada versión se publica a la vez en GitHub (release `vX.Y.Z`) y en
[PyPI](https://pypi.org/project/orange-gualbe-fund/).

## 0.1.0

Primera versión (en construcción, sin publicar).

- Núcleo sin interfaz: motor con PyTorch en una carpeta y un proceso aparte, almacén versionado
  de modelos, catálogo de 20 modelos con búsqueda en Hugging Face, exportación e importación, y
  adaptadores de TabICL, TabFM, Chronos-2, Chronos-3, TimesFM 3, DINOv2, SigLIP 2 y timm.
- Los modelos del catálogo se reconocen por la huella de sus pesos: un fichero importado que no diga de
  dónde sale, o lo invente, conserva las condiciones de uso del modelo. Unos pesos modificados no se
  reconocen.
- Fotos HEIC del iPhone, y pronósticos de TimesFM que no cambian con las series que los acompañan.
- TabPFN: inicio de sesión en la web de sus autores, con su propia biblioteca y sin terminal.
- **Model Explorer**: los modelos en fichas y en un mapa, con sus condiciones de uso, filtros, búsqueda en
  Hugging Face (por tareas y por páginas, con sus tareas, sus áreas, su tamaño y su fecha, y los que se pueden usar aparte), radiografía de sus capas, descarga y uso con un botón, con pausa, y «Probar con mis datos» junto a referencias
  sencillas. El motor se instala, se repara y se borra desde aquí.
- **Foundation Learner**: clasificar y predecir valores con tablas o imágenes. Funciona en Test & Score, Test &
  Score Pro y Predictions, y se guarda con la referencia al modelo, no con sus pesos ni la
  ruta de las imágenes.
- **Foundation Forecaster**: pronóstico de una o varias series con su abanico de incertidumbre, covariables y
  prueba con el final escondido. Reconoce las series de días laborables. Compatible con Orange3-Timeseries, sin necesitarlo.
- **Foundation Embeddings**: representación de las imágenes de una carpeta o de una tabla, con un mapa de
  miniaturas en el que se seleccionan. No necesita Image Analytics.
- **Model Registry**: los modelos y sus versiones en un árbol, con su estado, su licencia y su última evaluación.
  Comparar dos, activar, volver atrás, anotar, archivar, borrar, exportar e importar, y cuánto ocupa cada uno, con
  una limpieza que dice antes qué quita.
- **Foundation Evaluation**: medir uno o varios modelos con los mismos cortes que sus referencias, sin fugas, con
  calibración, coste y una prueba de si la diferencia puede ser azar. Se para y se sigue, la evaluación se guarda en
  el modelo y se puede repetir para ver si sale lo mismo. Compatible con los widgets Evaluate de Orange.
- **Model Designer**: un modelo propio de tablas, series o imágenes, dibujado por bloques que se cambian ahí mismo,
  en tres tamaños; o cómo se ajusta uno descargado. Dice los parámetros, la memoria y el tiempo, y avisa de lo que no
  cuadra. No necesita el motor.
- **Model Trainer**: entrenar con pequeños ajustes (LoRA), solo la salida o desde cero, con curvas en vivo, parada
  temprana y tiempo restante medido. Se pausa y se sigue, también después de un apagón, y sale lo mismo. Aparta filas
  para medir al final junto al modelo sin ajustar y a una referencia, y dice si no ha mejorado.
- Las versiones propias recuerdan, sin guardar los datos, qué filas, series o imágenes han visto: Foundation Learner,
  Forecaster y Evaluation avisan o se niegan a medirlas con ellas.
- Cinco workflows de ejemplo con sus datos: qué modelos hay, una tabla frente a CatBoost, pronósticos con su intervalo,
  imágenes con doce etiquetas, y ajustar un modelo y comprobar si ha mejorado. Se abren sin descargar nada.
- Manual de usuario en español (Word, PDF y web), con los ocho widgets control a control y diez ejercicios con sus
  capturas y sus cifras medidas.
