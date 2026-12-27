# Cambios

Cada versión se publica a la vez en GitHub (release `vX.Y.Z`) y en
[PyPI](https://pypi.org/project/orange-gualbe-fund/).

## 0.2.0 (2026-12-27)

- Nuevo: el manual de usuario se abre desde Orange, en **Help → Add-on User Manuals → Foundation Models**. En ese submenú aparecen los manuales de todos los add-ons `orange_gualbe` instalados que ya incluyan esta novedad.
- La página del add-on en GitHub y en PyPI tiene las mismas secciones en inglés y en español, con las condiciones de la licencia completas en los dos idiomas.
- El manual se publica en PDF y en la web; ya no en Word.
- Los ocho widgets, el motor y los modelos no cambian: no hay que descargar ni repetir nada.

*In English: the user manual (in Spanish) opens from Help → Add-on User Manuals. The widgets, the engine and the models do not change.*

## 0.1.0 (2026-12-25)

Primera versión.

**orange_gualbe_fund** lleva los modelos fundacionales a [Orange Data Mining](https://orangedatamining.com/): modelos que otros ya han entrenado con enormes cantidades de datos, para usarlos con tus tablas, tus series temporales y tus imágenes. Sin escribir código y sin que tus datos salgan del ordenador. Los widgets y su ayuda están en inglés y en español.

*In English: foundation models for tables, time series and images in Orange. Widgets and help are in English and Spanish; see the [README](https://github.com/gualbe/orange_gualbe_fund#english).*

### Los ocho widgets

- **Model Explorer**: qué modelos hay, para qué sirven, cuánto ocupan y qué permite su licencia. Trae 20 modelos revisados y busca más en Hugging Face. Los descarga, los mira por dentro y los prueba con tus datos.
- **Foundation Learner**: clasifica o predice valores con tablas o imágenes. Funciona con Test and Score y Predictions.
- **Foundation Forecaster**: pronostica una o muchas series temporales y dibuja su incertidumbre. Admite covariables, como precios o promociones.
- **Foundation Embeddings**: convierte imágenes en números, para usarlos con cualquier widget, y las coloca en un mapa donde las parecidas quedan cerca.
- **Model Designer**: dibuja por bloques un modelo propio, o decide cómo se ajusta uno descargado. Dice cuánta memoria y cuánto tiempo pedirá entrenarlo.
- **Model Trainer**: lo entrena con tus datos, con curvas en vivo y pausa. Aparta una parte de los datos para medir al final si ha merecido la pena.
- **Model Registry**: tus modelos y sus versiones. Se comparan, se vuelve a una anterior, se exportan, se importan y se libera espacio.
- **Foundation Evaluation**: mide uno o varios modelos con tus datos, siempre junto a referencias sencillas, y dice si la diferencia puede deberse al azar. Avisa cuando reconoce que un modelo ajustado ya había visto esos datos.

### Qué se descarga aparte

El paquete no incluye ningún modelo ni las bibliotecas que los hacen funcionar. Se descargan solo cuando pulsas el botón que lo dice:

- **El motor** (PyTorch y otras bibliotecas), una sola vez: unos 230 MB de descarga y 0,9 GB en el disco de un Mac. Queda en su propia carpeta, y tu Orange no cambia.
- **Cada modelo**, cuando lo eliges: de 15 MB a 1,6 GB los revisados. Cada uno tiene su licencia. Algunos son solo para investigación o no permiten el uso comercial: el widget enseña sus condiciones y pide aceptarlas antes de descargarlos. TabPFN pide además iniciar sesión en la web de sus autores.

### Ejemplos y manual

- Cinco workflows de ejemplo con sus datos, en **Help → Example Workflows**. Al abrirlos no se descarga nada.
- Manual de usuario en español, con diez ejercicios paso a paso: en [la web](https://gualbe.github.io/orange_gualbe_fund/), [PDF](https://github.com/gualbe/orange_gualbe_fund/blob/main/manual/Manual_usuario_orange_gualbe_fund.pdf) y Word (hasta la 0.2.0).

### Dónde funciona

- Orange 3.32 o posterior. El motor necesita Python 3.11 o 3.12 y, en Mac, un procesador de Apple y macOS 14 o posterior. No hay motor para los Mac con procesador Intel.
- Se ha probado en un Mac con Apple M4 Max, con Orange 3.40 (Python 3.11) y 3.41 (Python 3.12). Hay motor para Windows y Linux de 64 bits (x86), pero allí todavía no se ha probado, y tampoco con tarjetas NVIDIA.
- La conexión de TabPFN con la web de sus autores se ha probado con un servidor simulado, no con el real.

Si algo falla, cuéntalo en [las incidencias del proyecto](https://github.com/gualbe/orange_gualbe_fund/issues).
