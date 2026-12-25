# orange_gualbe_fund

[![PyPI](https://img.shields.io/pypi/v/orange-gualbe-fund)](https://pypi.org/project/orange-gualbe-fund/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25637803.svg)](https://doi.org/10.5281/zenodo.25637803)

[English](#english) · [Español](#español)

## English

Foundation models for [Orange Data Mining](https://orangedatamining.com/): use models that others have
already trained with huge amounts of data, for your tables, time series and images. Explore, download,
design, train, version and check them, without writing code and without sending your data anywhere.

### Installation

In Orange: **Options → Add-ons…**, **Add more…**, type `orange_gualbe_fund` and restart Orange. Or, with
the Python of Orange, `pip install orange_gualbe_fund`.

The models need libraries that Orange does not include (**the engine**: 230 MB to download, 0.9 GB on
disk). A button in the widgets installs them in their own folder: your Orange does not change. Models are
downloaded one by one, when you ask for them, each under its own licence.

**Requirements.** Orange 3.32 or later. The engine needs Python 3.11 or 3.12 and, on a Mac, Apple Silicon and
macOS 14 or later; there is no engine for Intel Macs. It has been tested on Macs with Apple Silicon. There is
also an engine for 64-bit (x86) Windows and Linux, but it has not been tested there yet, nor with NVIDIA cards.

### Example workflows

In Orange, **Help → Example Workflows**: five workflows whose titles start with “Foundation Models”.
Opening them downloads nothing; each widget says what is missing and gets it with one button.

### User manual

A practical guide with ten step-by-step exercises, screenshots and solutions. **The manual is in Spanish**;
the help of each widget (F1) is in English too:

- [Manual on the web (Spanish)](https://gualbe.github.io/orange_gualbe_fund/), with a search box
- [Manual in PDF (Spanish)](https://github.com/gualbe/orange_gualbe_fund/blob/main/manual/Manual_usuario_orange_gualbe_fund.pdf)
- [Manual in Word (Spanish)](https://github.com/gualbe/orange_gualbe_fund/blob/main/manual/Manual_usuario_orange_gualbe_fund.docx)

### Widgets

| Widget | What it does |
|---|---|
| **Model Explorer** | Which models there are, what for and under which terms; downloads and tries them. |
| **Foundation Learner** | Classifies or predicts values, from tables or images. |
| **Foundation Forecaster** | Forecasts time series and draws how sure it is. |
| **Foundation Embeddings** | Turns images into numbers and places them on a map. |
| **Model Designer** | Draws a model of your own, block by block, or decides how to tune a downloaded one. |
| **Model Trainer** | Trains it with your data, with live curves, pause and resume, and says whether it was worth it. |
| **Model Registry** | Your models and their versions: compare, go back, export, import and free space. |
| **Foundation Evaluation** | Measures one or several models with your data, next to simple references, and says how sure it is. |

### Licence

GPL-3.0-or-later, with the additional terms in
[`NOTICE`](https://github.com/gualbe/orange_gualbe_fund/blob/main/NOTICE). Author: Gualberto Asencio Cortés.

The engine and the models are not part of this package: they are downloaded when you ask for them, each under its
own licence. Some models do not allow commercial use or redistribution; the widgets show their terms before the
download. The data of the examples are in the public domain (CO₂ at Mauna Loa) or were made for this add-on.

### Citing

Cite the add-on with its DOI, [10.5281/zenodo.25637803](https://doi.org/10.5281/zenodo.25637803), which always leads to the latest
version:

> Asencio Cortés, G. (2026). *orange_gualbe_fund* [Software]. Zenodo.
> https://doi.org/10.5281/zenodo.25637803

## Español

Modelos fundacionales para tablas, imágenes y series temporales: explorar, descargar, diseñar, entrenar, versionar y validar, para Orange Data Mining

Add-on para [Orange Data Mining](https://orangedatamining.com/) con la categoría
de widgets **Foundation Models**.

### Instalación

Desde Orange: menú **Options → Add-ons…**, botón **Add more…**, escribe
`orange_gualbe_fund` y reinicia Orange.

O con `pip`, en el mismo entorno de Python que Orange:

```bash
pip install orange_gualbe_fund
```

Los modelos necesitan bibliotecas que Orange no trae (**el motor**: 230 MB de descarga y 0,9 GB en el
disco). Un botón de los widgets las instala en su propia carpeta: tu Orange no cambia. Los modelos se
descargan de uno en uno, cuando los pides, cada uno con su licencia.

**Requisitos.** Orange 3.32 o posterior. El motor necesita Python 3.11 o 3.12 y, en Mac, Apple Silicon y macOS 14
o posterior; no hay motor para los Mac con procesador Intel. Se ha probado en Mac con Apple Silicon. También hay
motor para Windows y Linux de 64 bits (x86), pero allí todavía no se ha probado, y tampoco con tarjetas NVIDIA.

### Workflows de ejemplo

En Orange, **Help → Example Workflows**: cinco workflows cuyo título empieza por «Foundation Models». Al
abrirlos no se descarga nada; cada widget dice qué falta y lo consigue con un botón.

### Manual de usuario

Guía práctica con diez ejercicios paso a paso, capturas y soluciones:

- [Manual en la web](https://gualbe.github.io/orange_gualbe_fund/), con buscador
- [Manual en PDF](https://github.com/gualbe/orange_gualbe_fund/blob/main/manual/Manual_usuario_orange_gualbe_fund.pdf)
- [Manual en Word](https://github.com/gualbe/orange_gualbe_fund/blob/main/manual/Manual_usuario_orange_gualbe_fund.docx)

### Widgets

| Widget | Qué hace |
|---|---|
| **Model Explorer** | Modelos disponibles, para qué sirven y con qué condiciones; los descarga y los prueba. |
| **Foundation Learner** | Clasifica o predice valores, con tablas o imágenes. |
| **Foundation Forecaster** | Pronostica series temporales y dibuja su incertidumbre. |
| **Foundation Embeddings** | Convierte imágenes en números y las coloca en un mapa. |
| **Model Designer** | Dibuja un modelo propio por bloques, o decide cómo se ajusta uno descargado, con su memoria y su tiempo. |
| **Model Trainer** | Lo entrena con tus datos, con curvas en vivo, pausa y reanudación, y dice si ha merecido la pena. |
| **Model Registry** | Los modelos descargados y sus versiones: comparar, volver atrás, exportar, importar y liberar espacio. |
| **Foundation Evaluation** | Mide uno o varios modelos con tus datos, junto a referencias sencillas, y dice con qué seguridad. |

### Desarrollo

La ayuda (F1) se genera con Sphinx dentro del paquete, antes de empaquetar:

```bash
python -m sphinx -b html doc orangecontrib/orange_gualbe_fund/_help/html
```

Los ejemplos los monta `assets/generar_ejemplos.py` con los widgets reales, y
`assets/ejecutar_ejemplos.py` los ejecuta con el motor de verdad y contrasta las cifras de sus notas.

El manual en Word y PDF (`manual/`) y su versión web (`docs/`) salen de los mismos textos con
`manual/fuentes/generar.sh`; no se editan a mano. No confundas `docs/` con `doc/`, la ayuda de Orange.

### Mantenimiento y publicación en PyPI

Este repositorio es la **fuente de verdad** del add-on. La publicación en
[PyPI](https://pypi.org/project/orange-gualbe-fund/) es automática mediante
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/): al publicar una
release `vX.Y.Z` en GitHub, el workflow `.github/workflows/publish.yml` genera la
ayuda, construye el paquete, lo sube a PyPI y adjunta los ficheros a la release.
El workflow rechaza la publicación si la etiqueta no coincide con la versión de
`pyproject.toml`.

### Licencia y autoría

**Autor:** Gualberto Asencio Cortés · Copyright © 2026.

`orange_gualbe_fund` es software libre bajo la licencia
[GPL-3.0-or-later](https://github.com/gualbe/orange_gualbe_fund/blob/main/LICENSE)
(GNU GPL versión 3 o posterior), la misma familia de licencia que Orange, del que
el add-on importa y hereda clases.

Además, al amparo del artículo 7 de la GPL-3, el fichero
[`NOTICE`](https://github.com/gualbe/orange_gualbe_fund/blob/main/NOTICE) añade
unos términos adicionales que se aplican al material del autor:

- **Atribución (7 b):** toda copia o versión modificada, completa o parcial, debe
  conservar el aviso de copyright y la atribución de autoría a Gualberto Asencio
  Cortés en los ficheros fuente, en la documentación y en `NOTICE`.
- **Origen y versiones modificadas (7 c):** no se puede falsear el origen del
  material; las versiones modificadas deben marcarse como distintas del original
  y no pueden presentarse como el add-on original ni como publicadas o
  respaldadas por su autor.
- **Nombres (7 e):** no se concede ningún derecho sobre los nombres
  «orange_gualbe», «Orange Gualbe» ni «Gualbe».

**Forks y versiones derivadas.** Puedes estudiar, modificar y redistribuir el
código en los términos de la GPL-3, pero si distribuyes una versión modificada
debes publicarla con otro nombre de paquete y de proyecto (que no contenga esos
nombres), indicar que es una versión modificada de `orange_gualbe_fund` y no
presentarla como oficial ni como obra del autor.

**Cómo citar.** Cita el add-on con su DOI general de Zenodo,
[10.5281/zenodo.25637803](https://doi.org/10.5281/zenodo.25637803), que remite siempre a la
última versión (cada una tiene además el suyo). También puedes tomar los metadatos de
[`CITATION.cff`](https://github.com/gualbe/orange_gualbe_fund/blob/main/CITATION.cff)
(GitHub ofrece «Cite this repository» con el formato APA o BibTeX), por ejemplo:

> Asencio Cortés, G. (2026). *orange_gualbe_fund* (versión X.Y.Z)
> [Software]. Zenodo. https://doi.org/10.5281/zenodo.25637803

**Componentes de terceros.** El add-on depende de Orange Data Mining (GPL-3.0 o
posterior, Bioinformatics Laboratory, Universidad de Liubliana), que se instala
aparte. No se ha copiado código de Orange ni de otros proyectos.

El motor (PyTorch y otras bibliotecas) y los modelos tampoco van en el paquete: se descargan cuando los pides, cada
uno con su licencia. Algunos modelos no permiten el uso comercial o su redistribución; el add-on enseña sus
condiciones y pide aceptarlas antes de descargarlos, y las versiones que salgan de ellos las heredan. De los datos
de ejemplo, el CO₂ de Mauna Loa (Keeling y Whorf, Scripps Institution of Oceanography) es de dominio público, y las
ventas y los dibujos se han inventado para este add-on. El detalle está en `NOTICE`.
