# orange_gualbe_fund

Modelos fundacionales para tablas, imágenes y series temporales: explorar, descargar, diseñar, entrenar, versionar y validar, para Orange Data Mining

Add-on para [Orange Data Mining](https://orangedatamining.com/) con la categoría
de widgets **Foundation Models**.

## Instalación

Desde Orange: menú **Options → Add-ons…**, botón **Add more…**, escribe
`orange_gualbe_fund` y reinicia Orange.

O con `pip`, en el mismo entorno de Python que Orange:

```bash
pip install orange_gualbe_fund
```

## Widgets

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

## Workflows de ejemplo

En Orange, menú **Help → Example Workflows**: el título de los ejemplos de este
add-on empieza por «Foundation Models».

Se describen en `assets/generar_ejemplos.py`, que los monta con los widgets reales
y los guarda en `orangecontrib/orange_gualbe_fund/tutorials/`:

```bash
python assets/generar_ejemplos.py
```

## Ayuda de los widgets

La ayuda (F1 / icono "?") se genera con Sphinx dentro del propio paquete y debe
reconstruirse antes de empaquetar:

```bash
pip install sphinx
python -m sphinx -b html doc orangecontrib/orange_gualbe_fund/_help/html
```

## Mantenimiento y publicación en PyPI

Este repositorio es la **fuente de verdad** del add-on. La publicación en
[PyPI](https://pypi.org/project/orange-gualbe-fund/) es automática mediante
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/): al publicar una
release `vX.Y.Z` en GitHub, el workflow `.github/workflows/publish.yml` genera la
ayuda, construye el paquete, lo sube a PyPI y adjunta los ficheros a la release.
El workflow rechaza la publicación si la etiqueta no coincide con la versión de
`pyproject.toml`.

## Licencia y autoría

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

**Cómo citar.** Si usas el add-on en un trabajo académico, cítalo con los
metadatos de [`CITATION.cff`](https://github.com/gualbe/orange_gualbe_fund/blob/main/CITATION.cff)
(GitHub ofrece «Cite this repository» con el formato APA o BibTeX), por ejemplo:

> Asencio Cortés, G. (2026). *orange_gualbe_fund* (versión X.Y.Z)
> [Software]. https://github.com/gualbe/orange_gualbe_fund

**Componentes de terceros.** El add-on depende de Orange Data Mining (GPL-3.0 o
posterior, Bioinformatics Laboratory, Universidad de Liubliana), que se instala
aparte. No se ha copiado código de Orange ni de otros proyectos.
