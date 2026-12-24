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
- Repo público (**aún sin crear**) https://github.com/gualbe/orange_gualbe_fund (rama `main`, fuente de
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
  de uno descargado o se entrenan con etiquetas. El preentrenamiento de imágenes sin etiquetas, a la 0.2.0.
- **Publicar (repo, push, PyPI, release, instalar en las apps, GitHub Pages) exige su permiso expreso, versión
  a versión. Todavía no lo ha dado para ninguna.**

## Reglas del motor

- PyTorch y las bibliotecas de los modelos **nunca** se instalan en las apps de Orange ni se importan en su
  proceso: van en una carpeta propia y en un proceso aparte (motivos en el punto 3 del plan; trampas 71 a 73).
- Nunca se ejecuta código descargado con un modelo (`trust_remote_code` desactivado). Los `.ckpt` y `.pt` se
  abren en modo solo pesos, dentro del proceso motor, y se guardan en safetensors. Nada de pickle.
- Solo hay red cuando el usuario pulsa. Los datos no salen del equipo. No se guardan cuentas ni claves, y no se
  esquiva el inicio de sesión ni la aceptación de licencia de ningún modelo (TabPFN).
- Un fallo no es un 0: se enseña aparte, con su causa. Toda métrica va junto a su referencia.

## Widgets

| Widget | Fichero / clase | Qué hace |
|---|---|---|
| Ejemplo | `owejemplo.py` / `OWEjemplo` | Widget de la plantilla: sustitúyelo por el primero real. |

## Workflows de ejemplo

Al menos tres, en `orangecontrib/orange_gualbe_fund/tutorials/` (Help → Example Workflows).
Se describen en `assets/generar_ejemplos.py` y se generan con el Python de Orange.app.
`tests/test_ejemplos.py` los abre y contrasta lo que dicen las notas: si cambia un
widget o sus ajustes, hay que regenerarlos.

## Pruebas

```bash
../orange-hub/scripts/probar.sh .            # humo + tests/test_*.py + ayuda + paquete
../orange-hub/scripts/probar.sh . --rapido   # solo humo y tests, en Orange.app
```

Cada `tests/test_*.py` es un script ejecutable con el Python de Orange que sale con
código distinto de 0 si algo falla.

## Ficheros comunes con los otros add-ons

Iguales en todos salvo el nombre del paquete: `.github/workflows/publish.yml`,
`.gitignore`, `LICENSE`, `assets/ejemplos_lienzo.py`,
`tests/comprobar_wheel_ejemplos.py`, `doc/conf.py` (salvo idioma y estáticos), la estructura de
`pyproject.toml` y la cabecera de `widgets/__init__.py` (`WIDGET_HELP_PATH`). Si un
cambio toca uno de ellos, dilo en el informe a la coordinadora.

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

- Sustituir el widget de ejemplo por los widgets reales.
