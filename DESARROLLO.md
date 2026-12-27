# Desarrollo de orange_gualbe_fund

## Entorno

```bash
git clone https://github.com/gualbe/orange_gualbe_fund.git
cd orange_gualbe_fund
python -m venv .venv && source .venv/bin/activate
pip install Orange3 PyQt5 sphinx
pip install -e .
python -m Orange.canvas
```

PyTorch y las bibliotecas de los modelos no van en ese entorno: las instala el propio add-on, en su carpeta, y las usa
desde un proceso aparte.

## Pruebas

Cada `tests/test_*.py` se ejecuta con el Python de Orange y sale con un código distinto de 0 si algo falla. Usan modelos
y servidores de mentira: ni descargan nada ni tocan los modelos de quien las ejecuta.

```bash
python tests/test_aprender.py
```

Con el motor y los modelos de verdad, en una carpeta aparte (usa la red y ocupa unos 6 GB):

```bash
python assets/verificar_motor.py <carpeta> preparar
python assets/verificar_entrenar.py <carpeta>
```

El principio de cada guion dice qué partes tiene.

## Motor y catálogo

`orangecontrib/orange_gualbe_fund/core/engine.lock.json` (los paquetes del motor) y `catalog.json` (los modelos revisados)
no se editan a mano. Los hacen `assets/generar_bloqueo.py` y `assets/generar_catalogo.py`; después hay que pasar
`assets/verificar_motor.py` en cada versión de Python.

## Cabecera del README

`assets/banner.svg` sale de la descripción de `pyproject.toml` y del icono y el color de la categoría:

```bash
python3 assets/cabecera.py
```

## Workflows de ejemplo

Los monta `assets/generar_ejemplos.py` con los widgets reales y los guarda en
`orangecontrib/orange_gualbe_fund/tutorials/`. Sus datos los hace `assets/generar_datos.py`:

```bash
python assets/generar_ejemplos.py
```

`assets/ejecutar_ejemplos.py` los ejecuta con el motor de verdad y contrasta las cifras de sus notas.

## Ayuda de los widgets

La ayuda (F1 o el icono «?») se genera con Sphinx dentro del paquete, antes de empaquetar:

```bash
python -m sphinx -b html doc orangecontrib/orange_gualbe_fund/_help/html
```

## Manual de usuario

El PDF (`manual/`) y la versión web (`docs/`, que publica GitHub Pages) salen de los mismos textos con
`manual/fuentes/generar.sh`; no se editan a mano. Funciona en macOS, con Orange y LibreOffice instalados. Con
`--capturas` repite antes los ejercicios, con el motor y los modelos de uso libre. El guion hace también un Word, que se
queda en el equipo donde se genera: no se sube. [`manual/fuentes/web/LEEME.md`](manual/fuentes/web/LEEME.md) explica cómo
se hace la web. No confundas `docs/` con `doc/`, la ayuda de Orange.

En Orange, el manual se abre desde **Help → Add-on User Manuals** (`orangecontrib/orange_gualbe_fund/_manuales.py`).

## Mantenimiento y publicación en PyPI

Este repositorio es la **fuente de verdad** del add-on. La publicación en
[PyPI](https://pypi.org/project/orange-gualbe-fund/) es automática mediante
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/): al publicar una release `vX.Y.Z` en GitHub, el workflow
`.github/workflows/publish.yml` genera la ayuda, construye el paquete, lo sube a PyPI y adjunta los ficheros a la release.
El workflow rechaza la publicación si la etiqueta no coincide con la versión de `pyproject.toml`.
