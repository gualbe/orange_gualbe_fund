# orange_gualbe_fund

<p align="center">
  <img src="https://raw.githubusercontent.com/gualbe/orange_gualbe_fund/main/assets/banner.svg" alt="orange_gualbe_fund" width="860">
</p>

<p align="center">
  <a href="https://pypi.org/project/orange-gualbe-fund/"><img src="https://img.shields.io/pypi/v/orange-gualbe-fund?label=PyPI&color=blue" alt="PyPI"></a>
  <a href="https://github.com/gualbe/orange_gualbe_fund/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue" alt="License: GPL-3.0-or-later"></a>
  <a href="https://orangedatamining.com/"><img src="https://img.shields.io/badge/Orange3-add--on-F7941D" alt="Orange3 add-on"></a>
  <a href="https://doi.org/10.5281/zenodo.25637803"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25637803.svg" alt="DOI"></a>
</p>

**[English](#english)** · **[Español](#español)**

## English

Add-on for [Orange Data Mining](https://orangedatamining.com/) that brings foundation models to your tables, time
series and images: models that others have already trained with huge amounts of data. It adds the **Foundation Models**
category, with eight widgets to explore, download, design, train, version and check them, without writing code and
without sending your data anywhere.

The widgets and their help are in English and Spanish; the language is chosen in the status bar of any of them.

### Widgets

| Widget | What it does |
|---|---|
| **Model Explorer** | Which models there are, what for and under which terms; downloads and tries them. |
| **Foundation Learner** | Classifies or predicts values, from tables or images. |
| **Foundation Forecaster** | Forecasts time series and draws how sure it is. |
| **Foundation Embeddings** | Turns images into numbers and places them on a map. |
| **Model Designer** | Draws a model of your own, block by block, or decides how to tune a downloaded one, with the memory and time it will take. |
| **Model Trainer** | Trains it with your data, with live curves, pause and resume, and says whether it was worth it. |
| **Model Registry** | Your models and their versions: compare, go back, export, import and free space. |
| **Foundation Evaluation** | Measures one or several models with your data, next to simple references, and says how sure it is. |

### Installation

In Orange: **Options → Add-ons… → Add more…**, type `orange_gualbe_fund`, and restart Orange. Or with `pip`, in the
same Python environment as Orange:

```bash
pip install orange_gualbe_fund
```

The models need libraries that Orange does not include (**the engine**: 230 MB to download, 0.9 GB on disk). A button
in the widgets installs them in their own folder: your Orange does not change. Models are downloaded one by one, when
you ask for them, each under its own license.

**Requirements.** Orange 3.32 or later. The engine needs Python 3.11 or 3.12 and, on a Mac, Apple Silicon and macOS 14
or later; there is no engine for Intel Macs. Tested on Macs with Apple Silicon, with Orange 3.40 and 3.41. There is also
an engine for 64-bit (x86) Windows and Linux, but it has not been tested there yet, nor with NVIDIA cards.

### Example workflows

In Orange, **Help → Example Workflows**: five workflows whose titles start with “Foundation Models”, with their data and
with notes in English and Spanish. Opening them downloads nothing; each widget says what is missing and gets it with one
button.

1. Which models there are for a table.
2. A table, against a classic method such as CatBoost.
3. Forecasts that say how sure they are.
4. Classifying images with only twelve labels.
5. Tuning a model, keeping its versions and checking whether it was worth it.

### User manual

In Orange, **Help → Add-on User Manuals → Foundation Models**. It is a practical guide in Spanish, with ten step-by-step
exercises, screenshots and solutions. The help of each widget (F1) is in English and Spanish.

- [Manual on the web (Spanish)](https://gualbe.github.io/orange_gualbe_fund/), with a search box and the examples to download
- [Manual in PDF (Spanish)](https://github.com/gualbe/orange_gualbe_fund/blob/main/manual/Manual_usuario_orange_gualbe_fund.pdf)

### Development

How to build, test and publish it: [`DESARROLLO.md`](https://github.com/gualbe/orange_gualbe_fund/blob/main/DESARROLLO.md) (in Spanish). What changed in each version:
[`CHANGELOG.md`](https://github.com/gualbe/orange_gualbe_fund/blob/main/CHANGELOG.md) (in Spanish).

### License and authorship

**Author:** Gualberto Asencio Cortés · Copyright © 2026.

`orange_gualbe_fund` is free software under the [GPL-3.0-or-later](https://github.com/gualbe/orange_gualbe_fund/blob/main/LICENSE) (GNU GPL version 3 or later), the same
family of licenses as Orange, from which the add-on imports and inherits classes.

In addition, under section 7 of the GPL-3, the [`NOTICE`](https://github.com/gualbe/orange_gualbe_fund/blob/main/NOTICE) file adds some terms that apply to the author's
material:

- **Attribution (7 b):** every copy or modified version, whole or partial, must keep the copyright notice and the
  attribution of authorship to Gualberto Asencio Cortés in the source files, in the documentation and in `NOTICE`.
- **Origin and modified versions (7 c):** the origin of the material must not be misrepresented; modified versions must
  be marked as different from the original, and cannot be presented as the original add-on or as published or endorsed by
  its author.
- **Names (7 e):** no rights are granted on the names “orange_gualbe”, “Orange Gualbe” or “Gualbe”.

**Forks and derived versions.** You can study, modify and redistribute the code under the terms of the GPL-3, but if you
distribute a modified version you must publish it under another package and project name (one that does not contain those
names), say that it is a modified version of `orange_gualbe_fund`, and not present it as official or as the author's work.

**Third-party components.** The add-on depends on Orange Data Mining (GPL-3.0 or later, Bioinformatics Laboratory,
University of Ljubljana), which is installed separately. No code has been copied from Orange or from other projects.

The engine (PyTorch and other libraries) and the models are not part of the package either: they are downloaded when you
ask for them, each under its own license. Some models do not allow commercial use or redistribution; the add-on shows
their terms and asks you to accept them before the download, and the versions made from them inherit those terms. Of the
example data, the CO₂ at Mauna Loa (Keeling and Whorf, Scripps Institution of Oceanography) is in the public domain, and
the sales and the drawings were made up for this add-on. The details are in `NOTICE`.

### Citing

With its general Zenodo DOI, which always leads to the latest version:

> Asencio Cortés, G. (2026). *orange_gualbe_fund* [Software]. Zenodo.
> https://doi.org/10.5281/zenodo.25637803

The metadata are in [`CITATION.cff`](https://github.com/gualbe/orange_gualbe_fund/blob/main/CITATION.cff); GitHub gives them in APA or BibTeX format with “Cite this
repository”. Each release also has its own DOI on Zenodo.

## Español

Add-on para [Orange Data Mining](https://orangedatamining.com/) que lleva los modelos fundacionales a tus tablas, series
temporales e imágenes: modelos que otros ya han entrenado con enormes cantidades de datos. Añade la categoría
**Foundation Models**, con ocho widgets para explorarlos, descargarlos, diseñarlos, entrenarlos, versionarlos y
validarlos, sin escribir código y sin que tus datos salgan del ordenador.

Los widgets y su ayuda están en inglés y en español; el idioma se elige en la barra de estado de cualquiera de ellos.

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

### Instalación

En Orange: **Options → Add-ons… → Add more…**, escribe `orange_gualbe_fund` y reinicia Orange. O con `pip`, en el mismo
entorno de Python que Orange:

```bash
pip install orange_gualbe_fund
```

Los modelos necesitan bibliotecas que Orange no trae (**el motor**: 230 MB de descarga y 0,9 GB en el disco). Un botón
de los widgets las instala en su propia carpeta: tu Orange no cambia. Los modelos se descargan de uno en uno, cuando los
pides, cada uno con su licencia.

**Requisitos.** Orange 3.32 o posterior. El motor necesita Python 3.11 o 3.12 y, en Mac, Apple Silicon y macOS 14 o
posterior; no hay motor para los Mac con procesador Intel. Se ha probado en Mac con Apple Silicon, con Orange 3.40 y
3.41. También hay motor para Windows y Linux de 64 bits (x86), pero allí todavía no se ha probado, y tampoco con
tarjetas NVIDIA.

### Workflows de ejemplo

En Orange, **Help → Example Workflows**: cinco workflows cuyo título empieza por «Foundation Models», con sus datos y con
notas en inglés y en español. Al abrirlos no se descarga nada; cada widget dice qué falta y lo consigue con un botón.

1. Qué modelos hay para una tabla.
2. Una tabla, frente a un método clásico como CatBoost.
3. Pronósticos que dicen lo seguros que están.
4. Clasificar imágenes con solo doce etiquetas.
5. Ajustar un modelo, guardar sus versiones y comprobar si ha merecido la pena.

### Manual de usuario

En Orange, **Help → Add-on User Manuals → Foundation Models**. Es una guía práctica en español, con diez ejercicios paso a
paso, capturas y soluciones. La ayuda de cada widget (F1) está en inglés y en español.

- [Manual en la web](https://gualbe.github.io/orange_gualbe_fund/), con buscador y los ejemplos para descargar
- [Manual en PDF](https://github.com/gualbe/orange_gualbe_fund/blob/main/manual/Manual_usuario_orange_gualbe_fund.pdf)

### Desarrollo

Cómo se construye, se prueba y se publica: [`DESARROLLO.md`](https://github.com/gualbe/orange_gualbe_fund/blob/main/DESARROLLO.md). Qué cambia en cada versión:
[`CHANGELOG.md`](https://github.com/gualbe/orange_gualbe_fund/blob/main/CHANGELOG.md).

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

**Componentes de terceros.** El add-on depende de Orange Data Mining (GPL-3.0 o
posterior, Bioinformatics Laboratory, Universidad de Liubliana), que se instala
aparte. No se ha copiado código de Orange ni de otros proyectos.

El motor (PyTorch y otras bibliotecas) y los modelos tampoco van en el paquete: se descargan cuando los pides, cada
uno con su licencia. Algunos modelos no permiten el uso comercial o su redistribución; el add-on enseña sus
condiciones y pide aceptarlas antes de descargarlos, y las versiones que salgan de ellos las heredan. De los datos
de ejemplo, el CO₂ de Mauna Loa (Keeling y Whorf, Scripps Institution of Oceanography) es de dominio público, y las
ventas y los dibujos se han inventado para este add-on. El detalle está en `NOTICE`.

### Cómo citar

Con su DOI general de Zenodo, que remite siempre a la última versión:

> Asencio Cortés, G. (2026). *orange_gualbe_fund* [Software]. Zenodo.
> https://doi.org/10.5281/zenodo.25637803

Los metadatos están en [`CITATION.cff`](https://github.com/gualbe/orange_gualbe_fund/blob/main/CITATION.cff); GitHub los da en formato APA o BibTeX con «Cite this
repository». Cada release tiene además su propio DOI en Zenodo.
