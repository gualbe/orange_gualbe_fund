# orange_gualbe_fund — Foundation Models

Modelos fundacionales para tablas, imágenes y series temporales: explorar, descargar, diseñar, entrenar, versionar y validar, para Orange Data Mining. Responde siempre en español de España. Esta carpeta es la de la
sesión de trabajo `fund-mant`; la coordinadora del grupo vive en
`../orange-hub` y te manda las peticiones.

Antes de tocar widgets, ayuda o empaquetado lee
`../orange-hub/conocimiento/trampas-orange.md`.

## Identidad

- Distribución y namespace: `orange_gualbe_fund` / `orangecontrib.orange_gualbe_fund` (en PyPI
  normalizado como `orange-gualbe-fund`).
- Categoría: «Foundation Models», color `#C2417C`.
- Dependencias: `Orange3>=3.32.0`.
- Repo público https://github.com/gualbe/orange_gualbe_fund (rama `main`, fuente de
  verdad) · PyPI https://pypi.org/project/orange-gualbe-fund/
- Ayuda bilingüe, con contenedores `lang-en` y `lang-es`; idioma base, `en`.

## Decisiones fijadas por el usuario

Petición 2026-12-23-fund-alta. **El plan completo y el resultado de la prueba de viabilidad están en
`../orange-hub/peticiones/2026-12-23-fund-alta.md`: léelo antes de trabajar.**

- Objetivo: «diseñar, generar, gestionar, versionar y validar con métricas modelos fundacionales para
  clasificación, regresión, predicción de series temporales, tanto para datos tabulares como para imágenes.
  Se debe poder explorar visualmente y descargar modelos pre-entrenados disponibles gratuitos, para usarlos
  como base».
- «Se debe poder descargar y usar tanto modelos libres como que no permitan uso comercial, porque solo se van
  a usar para investigación propia»: etiqueta, enlace, aceptación de las condiciones antes de la primera
  descarga y descarga desde el widget. La restricción la heredan las versiones derivadas.
- Público (GitHub, PyPI, Zenodo y GitHub Pages) y bilingüe EN/ES, como green: nombres de widgets, categoría y
  señales fijos en inglés; el resto, con `i18n.tr()`.
- En la 0.1.0, los modelos propios de tablas y series se pueden preentrenar desde cero; los de imágenes parten
  de uno descargado o se entrenan con etiquetas. El preentrenamiento de imágenes sin etiquetas queda para más adelante.
- **Publicar (repo, push, PyPI, release, instalar en las apps, GitHub Pages) exige su permiso expreso, versión a
  versión.** El permiso de una versión no vale para la siguiente: hay que volver a pedirlo.

## Reglas del motor

- PyTorch y las bibliotecas de los modelos **nunca** se instalan en las apps de Orange ni se importan en su
  proceso: van en una carpeta propia y en un proceso aparte (motivos en el punto 3 del plan; trampas 71 a 73).
- Nunca se ejecuta código descargado con un modelo (`trust_remote_code` desactivado). Los `.ckpt` y `.pt` se
  abren en modo solo pesos, dentro del proceso motor, y se guardan en safetensors. Nada de pickle.
- Solo hay red cuando el usuario pulsa. Los datos no salen del equipo. No se guardan cuentas ni claves, y no se
  esquiva el inicio de sesión ni la aceptación de licencia de ningún modelo (TabPFN).
- Un fallo no es un 0: se enseña aparte, con su causa. Toda métrica va junto a su referencia.
- El `.ows` y los modelos guardados llevan una referencia (`ModelRef`), nunca pesos ni rutas completas. La carpeta de
  fotos de Foundation Embeddings se guarda por su nombre, una clave y, si está junto al flujo, su ruta relativa; la
  completa queda en `folders.json`, en la carpeta de datos.

## Arquitectura

`orangecontrib/orange_gualbe_fund/api.py` es la parte pública. `core/` no importa Qt ni PyTorch.

| Módulo de `core/` | Qué hace |
|---|---|
| `models.py` | `Models`: puerta de entrada. Junta almacén, catálogo, motor y proceso: descargar, exportar, `predict_table/series/images`, `embed_series/images`. |
| `engine.py` + `engine.lock.json` | Instala (sin pip), comprueba, repara y borra los paquetes del motor, por versión de Python. Lo regenera `assets/generar_bloqueo.py`. |
| `client.py`, `worker.py`, `protocol.py` | Proceso motor persistente y sus mensajes: JSON y matrices en crudo, sin pickle. `worker.py` se lanza por su ruta con `-I -S` y no ve los paquetes de Orange. |
| `adapters/` | Un fichero por familia; `base.py` tiene la interfaz y los límites; `table.py`, `series.py` e `image.py`, lo común a cada tipo de datos; `tuning.py`, LoRA, cargar un ajuste y el paso de entrenar; `fit_*.py`, entrenar cada tipo de datos. No importan PyTorch a nivel de módulo. |
| `store.py`, `transfer.py` | Versiones con manifiesto JSON y contenido por SHA-256; exportar e importar zips (`.fundmodel`). |
| `catalog.py` + `catalog.json` | Modelos revisados, con commit y huellas. Lo regenera `assets/generar_catalogo.py`: no editar el JSON a mano. |
| `sources.py`, `http.py` | Hugging Face: buscar, ver por dentro con solo la cabecera y descargar. Lista cerrada de servidores. |
| `areas.py` | En qué áreas dicen sus autores que vale un modelo, por sus etiquetas, sus datos y su familia; nunca por el nombre. |
| `files.py`, `process.py`, `safetensors.py`, `cancel.py` | Escritura atómica, cerrojos entre procesos, lanzar sin `fork`, leer cabeceras, parar. |
| `reference.py` | `ModelRef`: lo que viaja entre widgets y se guarda. `available`, `default`. |
| `evaluations.py` | Leer las evaluaciones de un manifiesto, también las antiguas o importadas, y decir si dos son comparables. |
| `lineage.py` | Parentesco entre versiones y qué cambia de una a otra. |
| `setup.py` | Qué falta para usar un modelo (`pending`), conseguirlo (`prepare`) y si cabe (`fits_here`). |
| `design.py` | `Design`: una red propia por bloques o el ajuste de un modelo; plantillas, tamaños, parámetros con fórmula y límites. |
| `recipe.py` | Con qué números se entrena: propuesta, límites, memoria y tiempo calculados, y menos datos por paso si no cabe. |
| `training.py` | El bucle de entrenar, los puntos guardados y la lista de entrenamientos a medias (`Trainings`). |
| `trainer.py` | `train`: del encargo (`Order`) a la versión nueva. Qué se puede ajustar (`cannot_tune`) y por qué no se puede empezar. |
| `seen.py` | Qué filas, series e imágenes ha visto una versión, sin guardar los datos. |

Entre el motor y los widgets (sin Qt):

| Módulo | Qué hace |
|---|---|
| `runtime.py` | El `Models` de la sesión, compartido. `listening`: progreso y parar por hilo, para lo que llama Orange. |
| `learner.py` | `FoundationLearner` y sus modelos, para tablas e imágenes. |
| `images.py`, `imagemap.py` | Columnas de imágenes, carpetas, representación con caché; mapa plano y parecido entre clases. |
| `series.py`, `forecaster.py` | Leer series de una tabla; pronosticar, y el modelo compatible con Orange3-Timeseries. |
| `trial.py` | «Probar con mis datos», siempre con referencias sencillas. |
| `scores.py` | Medidas, y diferencia con su intervalo y su prueba (Nadeau y Bengio; t entre series; Holm). |
| `references.py` | Referencias: clase más frecuente o media, lineales, CatBoost o árboles de scikit-learn, último valor, ciclo y suavizado. |
| `evaluate.py` | Evaluar: `Plan` (cortes y huellas), `Evaluation` (parar, seguir, añadir modelos), `repeat`, `tolerance`, `estimate`. |
| `fitting.py` | Entrenar con datos de Orange: aprender, validar y apartar sin fugas, y la medida final (`Fitting`, `Result`). |
| `known.py` | Preguntar si una versión ya ha visto unos datos. |
| `i18n.py`, `i18n_es.py` | Textos del motor y de la interfaz. `tests/_claves_i18n.py` exige que no falte ni sobre ninguno. |

Carpeta de datos (`files.default_root()`): `~/Library/Application Support/orange_gualbe_fund`, la misma
para las dos apps. No sale de `environ.data_dir()`, que es distinta en el fork.

Cosas que no se ven en el código a la primera:

- Cada petición al proceso lleva todo lo que hace falta para contestarla; por eso, si muere, la siguiente
  lanza otro y sale bien.
- Al cambiar versiones en el bloqueo hay que volver a pasar `assets/verificar_motor.py` en los dos Python y
  comprobar `CONVERTIDOS` en `assets/generar_catalogo.py` (huellas de TabICL convertido).
- En Mac, XGBoost no trae OpenMP: usa el de PyTorch por `DYLD_FALLBACK_LIBRARY_PATH` (`client.py`).
- La GPU de Apple no tiene `float64`: Chronos-3 va al procesador, y TabFM de regresión recibe el objetivo en 32 bits.
- Chronos-3 pronostica aquí cada serie por separado. Su biblioteca mezcla por defecto las de una misma tanda
  (`cross_learning`), y el pronóstico de una cambia entonces según las demás: queda como opción, desactivada.
- La ficha de TabFM 1.1 pide un módulo (`tabfm_v1_1_0`) que Google no ha publicado: se usa el de la 1.0.
  Comprobado con sus pesos: encajan de forma estricta y acierta.
- TabPFN: `sources.download` se niega (`LoginRequired`). Se consigue desde Model Explorer con la biblioteca oficial, que
  abre el navegador del usuario; no se guarda nada suyo. Probado con un servidor falso, no con el de verdad.
- TimesFM y TabFM prohíben distribuir el modelo o lo ajustado con él: `forbids` lleva `distribution`, y
  exportar lo avisa.
- El motor guarda hasta 6 modelos cargados (`KEEP`, `SHARE` en `worker.py`): por eso alternarlos entre particiones no los
  recarga. El mismo modelo en procesador y en GPU cuenta como dos.
- TimesFM se llama por grupos de largura parecida (los mismos tramos de `input_patch_length`): si no, el
  pronóstico de una serie cambia con las que la acompañan.
- Un modelo del catálogo se reconoce por la huella de sus pesos, aunque llegue en un zip sin origen. Con pesos
  modificados no se puede, y la ayuda lo dice.
- Test & Score no admite tablas que solo lleven imágenes: hay que pasarlas antes por Foundation Embeddings.
- HEIC se lee con `pi-heif`, dentro del motor. `generar_bloqueo.py --actualizar` cambia versiones del bloqueo.
- Los cortes de `evaluate.make_cuts` no se pueden cambiar sin romper la repetición de lo ya guardado:
  `tests/test_evaluar.py` fija sus huellas (`ESPERADAS`).
- Un modelo que falla en un corte sale de todas las medias. Una mejora solo se llama mejora si p < 0,05 (`Report.sure`).
- Repetir da «lo mismo» si la diferencia es menor que una parte en mil o lo que cambian dos filas (`tolerance`).
  Entre procesador y GPU se ha medido, como mucho, 1e-6 en las medias.
- El «MAE» de Orange3-Timeseries es la mediana del error, no la media: por eso no coincide con el nuestro.
- Las tablas de resultados se ponen con `_evaluationview.show`: fija el ancho mínimo para que ninguna cifra se corte.
  Las capturas hay que mirarlas también con la letra del Mac (`QT_QPA_PLATFORM=cocoa`).
- Un entrenamiento se reconoce por su clave: diseño, receta, datos y base. Con los mismos se reanuda; si algo cambia es otro.
- Reanudar da lo mismo bit a bit, en el procesador y en la GPU de Apple, y `verificar_entrenar.py` no admite ninguna
  diferencia: con 5e-7 a los 200 pasos, a los 3.000 salía otro modelo. La causa era el gradiente de `torch.nn.Embedding` en
  esa GPU, que cambia al repetirlo; al entrenar se sustituye por un producto (`tuning._repeatable`). Si un adaptador nuevo
  no se repite igual, buscar la operación, no admitir una tolerancia.
- Las versiones guardadas antes de la fase 4 no llevan `training` en su manifiesto: `store.check_manifest` lo pone a `None`.
- La memoria de la GPU se mide antes de devolver la reserva (`Problem._spare`): después, el pico ya no se ve.
- Una versión se niega a predecir filas que ya ha visto si se conoce su objetivo, también en Test & Score.
- Para reconocer lo ya visto, un `.fundmodel` lleva mapas de bits con una sal propia (dos en tablas, uno en imágenes y series;
  menos de dos bits por fila en cada uno). Las huellas y la clave no salen del equipo.
- `recipe.memory` y `recipe.seconds` salen de medir en un M4 Max; `trainer.pace` corrige el tiempo con lo que tarda cada equipo.
- La memoria de un transformer de imágenes depende del cuadrado del número de trozos y de cómo reserva PyTorch en Mac (de 32 en
  32 MB, y de giga en giga si algo pasa de 10 MB): `recipe._pieces`. Desde cero, la validación va en lotes como los de aprender.
- `Problem._spare` vacía la reserva de la GPU solo si ha crecido en ese paso y pasa de lo que necesita uno solo: vaciarla en cada
  paso doblaba el tiempo. Si se cambia, repetir la memoria de tablas y series (`test_entrenar.py recetario` tiene las medidas).
- `Result.gain` solo lee: el remuestreo se hace una vez, en `Fitting.measure`, fuera del hilo de la ventana. `scores.single` da
  los mismos números que scikit-learn, en microsegundos; si se toca, `test_ajustar.py remuestreo` los compara.
- Una red convolucional tiene siempre cuatro etapas: timm no admite menos.
- El suavizado exponencial prueba también el ciclo del calendario cuando es débil. A esos les cuenta sus valores iniciales
  como parámetros, cosa que statsmodels no hace: sin contarlos, el AICc ve ciclos en puro ruido (`references._ets`).

## Widgets

| Widget | Fichero / clase | Qué hace |
|---|---|---|
| Model Explorer | `owmodelexplorer.py` / `OWModelExplorer` | Catálogo, búsqueda en Hugging Face, radiografía, descarga, motor y prueba con los datos. |
| Foundation Learner | `owfoundationlearner.py` / `OWFoundationLearner` | Clasificar y predecir valores con tablas o imágenes. |
| Foundation Forecaster | `owfoundationforecaster.py` / `OWFoundationForecaster` | Pronóstico de series con su incertidumbre. |
| Foundation Embeddings | `owfoundationembeddings.py` / `OWFoundationEmbeddings` | Imágenes a números, y mapa con miniaturas. |
| Model Designer | `owmodeldesigner.py` / `OWModelDesigner` | Diseñar un modelo propio por bloques, o cómo se ajusta uno descargado. |
| Model Trainer | `owmodeltrainer.py` / `OWModelTrainer` | Entrenar con curvas, pausa y reanudación, y medir con lo apartado. |
| Model Registry | `owmodelregistry.py` / `OWModelRegistry` | Versiones: parentesco, comparar, estados, exportar, importar, borrar y espacio. |
| Foundation Evaluation | `owfoundationevaluation.py` / `OWFoundationEvaluation` | Medir modelos junto a sus referencias, guardar y repetir. |

Lo común de los widgets: `_base.py` (`FundWidget`), `_model.py` (`ModelBox`), `_ready.py` (instalar y descargar),
`_shared.py` (aviso entre widgets, licencias), `_common.py` (piezas), `_evaluationview.py` (cómo se enseña una
evaluación), `_trainingview.py` (curvas y ficha de un entrenamiento) y `_blocks.py` (el diagrama).

## Workflows de ejemplo

Cinco, en `orangecontrib/orange_gualbe_fund/tutorials/` (Help → Example Workflows), que entre todos usan los ocho
widgets. Regla: se abren sin error y **sin descargar nada**, y cada widget dice qué falta y cómo conseguirlo; una nota
dice qué motor y qué modelo hacen falta y cuánto ocupan. Solo modelos de uso libre, y datos de Orange o propios.

- `assets/generar_ejemplos.py` los monta con los widgets reales (Python de Orange.app); `assets/generar_datos.py` rehace
  sus datos (`co2-mauna-loa.tab`, `shop-sales.tab` y `drawings/`).
- `tests/test_ejemplos.py` los abre sin motor ni modelos.
- `assets/ejecutar_ejemplos.py <almacén>` los ejecuta con el motor de verdad y contrasta las cifras de sus notas. Hay que
  pasarlo en los dos Python si cambia un widget, un ajuste, una nota o el bloqueo del motor.

## Manual de usuario

El PDF (`manual/`) y la web (`docs/`, GitHub Pages) salen de los mismos textos con `manual/fuentes/generar.sh`: no se editan a
mano. `docs/` no es `doc/`, la ayuda de Orange. Ninguno entra en el paquete. El Word del que salen se queda en el equipo
(`*.docx`, en `.gitignore`): no se sube ni se enlaza. En Orange, el manual se abre desde Help → Add-on User Manuals
(`_manuales.py`), que no importa nada del motor.

- Los textos: `generar_manual.py` (capítulos), `ejercicios_texto.py` (los diez ejercicios) y `apendice_python.py`, un
  programa que se ejecuta de verdad.
- `generar.sh --capturas` repite antes los ejercicios con el motor y los modelos libres, en un almacén aparte y sin ventanas.
  Las cifras que imprime `ejercicios.py` se contrastan a mano con los textos.
- `manual/fuentes/web/` es igual en todos los add-ons: se cambia en fs y se copia.
- Las capturas no se guardan. Si solo cambian los textos, valen las ya publicadas: las del PDF están dentro del Word local, en
  su orden, y las de la web, en `docs/assets/img`.
- Si cambia un widget: sus capturas, su apartado del capítulo 3 y, si cambian las cifras, su ejercicio y la tabla de 1.2.

## Pruebas

```bash
../orange-hub/scripts/probar.sh .            # humo + tests/test_*.py + ayuda + paquete
../orange-hub/scripts/probar.sh . --rapido   # solo humo y tests, en Orange.app
```

Con el motor y los modelos de verdad (usa la red, unos 6 GB; hay que repetirlo con el Python de las dos
apps, y las partes `ciclo`, `proceso`, `modelos` y `zip` se pueden lanzar a la vez):

```bash
PYTHONNOUSERSITE=1 /Applications/Orange.app/Contents/MacOS/python assets/verificar_motor.py <carpeta> preparar
```

- `verificar_motor.py` tiene además las partes `sesion` (inicio de sesión, con servidor falso), `heic` y `restringidos`
  (esta, solo con `--acepto-las-condiciones` y borrando después `<carpeta>/restringidos`).
- `tests/_modelos.py`: modelos de mentira para lo que hay por encima del motor. `tests/_qt.py`: abrir y cerrar widgets.
- `test_evaluar.py`, `test_foundationevaluation.py` y `test_modelregistry.py` son largos: aceptan el nombre de una parte, para
  lanzarlas a la vez.
- `assets/verificar_entrenar.py <carpeta> [parte…]`: entrenar con el motor y los modelos de verdad (fórmulas, medidas, cortes con
  reanudación, uso posterior y casos raros). Va después de `verificar_motor.py <carpeta> preparar`, no usa la red y no se pueden
  lanzar más de dos a la vez.
- `test_entrenar.py`, `test_ajustar.py`, `test_modeltrainer.py` y `test_modeldesigner.py` también aceptan el nombre de una parte.
- `manual/fuentes/web/comprobar.py docs manual/Manual_usuario_orange_gualbe_fund.docx` compara la web con el Word (enlaces,
  imágenes, textos y buscador). Lo pasa `generar.sh`; necesita su entorno de Python.

`assets/medir_apps.sh`, antes y después, comprueba que las apps no han cambiado. Los tests usan
`tests/_falso.py` (bibliotecas, ruedas y servidor falsos) y nunca la red ni el almacén del usuario.

Cada `tests/test_*.py` es un script ejecutable con el Python de Orange que sale con
código distinto de 0 si algo falla.

## Ficheros comunes con los otros add-ons

Iguales en todos salvo el nombre del paquete: `.github/workflows/publish.yml`,
`.gitignore`, `LICENSE`, `_manuales.py`, `tests/test_manuales.py`, `assets/cabecera.py`,
`assets/ejemplos_lienzo.py`, `manual/fuentes/web/`, `tests/comprobar_wheel_ejemplos.py`,
`doc/conf.py` (salvo idioma y estáticos), la estructura de `pyproject.toml` y la cabecera de
`widgets/__init__.py` (`WIDGET_HELP_PATH`) y su `registra(NAME)`. Si un cambio toca uno de
ellos, dilo en el informe a la coordinadora.

El README (el mismo en GitHub y PyPI) y la ficha de `pyproject.toml` siguen
`../orange-hub/conocimiento/presentacion.md`, y `probar.sh` lo comprueba. Cómo se construye y se
publica va en `DESARROLLO.md`. Si cambia la `description`, se rehace el banner con `assets/cabecera.py`.

Licencia y autoría: cada `.py` nuevo lleva la cabecera SPDX y de copyright de los
demás; `NOTICE` (términos adicionales del art. 7 de la GPL-3) y `CITATION.cff` se
mantienen al día, y `NOTICE` recoge cualquier componente o código de terceros.
`../orange-hub/scripts/comparar.sh <ruta>` muestra cuánto difiere.

## Cierre obligatorio de cada mantenimiento

Skill `orange-release`. En resumen: pruebas en verde → `version` en
`pyproject.toml` (parche para correcciones, menor para funciones nuevas) →
sección `## X.Y.Z (AAAA-MM-DD)` en `CHANGELOG.md` → si cambia un widget, su ayuda y
el README → commit en `main` («Descripción (X.Y.Z)») →
`../orange-hub/scripts/publicar.sh .` (push, release `vX.Y.Z`, CI a PyPI e
instalación en Orange.app y Orange-Gualbe.app). Los cambios que solo afectan al
repo no necesitan versión nueva.

## Pendientes conocidos

- La evaluación de series no usa covariables.
- Sin probar: Windows, Linux y CUDA; y TabPFN con su inicio de sesión real y sus pesos.
- SigLIP por nombre, sin interfaz.
- Sin ajuste todavía: SigLIP, TimesFM, TabFM (sin comprobar si su licencia lo permite) y Chronos-3 (sus autores no han
  publicado cómo). TabPFN no se ajusta por los límites de su licencia.
- Preentrenar imágenes sin etiquetas, sin versión fijada: en la fase 0 no sirvió.
