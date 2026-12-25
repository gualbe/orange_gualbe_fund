# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Soporte multi-idioma (inglés / español) del add-on, sin dependencias de Qt.

* ``tr(key)`` devuelve la traducción de una cadena escrita en inglés.
* El idioma activo se persiste en ``~/.config/orange_gualbe_fund/settings.json``
  y lo comparten todos los widgets.
* ``LocalizedMessage`` / ``LocalizedError`` permiten que el núcleo produzca
  mensajes que los widgets muestran en el idioma activo.
"""
import json
import locale
import os

LANGUAGES = ("en", "es")
LANGUAGE_NAMES = {"en": "English", "es": "Español"}
_state = {"lang": None}


def config_path():
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "orange_gualbe_fund", "settings.json")


def _default_language():
    try:
        loc = locale.getlocale()[0] or os.environ.get("LANG", "")
    except Exception:  # pylint: disable=broad-except
        loc = os.environ.get("LANG", "")
    return "es" if str(loc).lower().startswith("es") else "en"


def get_language():
    if _state["lang"] is None:
        lang = None
        try:
            with open(config_path(), encoding="utf-8") as f:
                lang = json.load(f).get("language")
        except (OSError, ValueError):
            lang = None
        _state["lang"] = lang if lang in LANGUAGES else _default_language()
        write_help_pref(_state["lang"])
    return _state["lang"]


def help_pref_path():
    """Fichero JS, dentro de la ayuda generada, que fija el idioma que muestra
    la documentación abierta con F1 / "?" (el visor de Orange no conserva
    localStorage entre sesiones y no admite parametros en la URL)."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "_help", "html", "_static", "lang_pref.js")


def write_help_pref(lang):
    path = help_pref_path()
    try:
        if os.path.isdir(os.path.dirname(path)):
            with open(path, "w", encoding="utf-8") as f:
                f.write('window.ORANGE_GUALBE_FUND_LANG = "%s";\n' % lang)
    except OSError:
        pass


def set_language(lang, persist=True):
    if lang not in LANGUAGES:
        raise ValueError(lang)
    _state["lang"] = lang
    write_help_pref(lang)
    if persist:
        try:
            os.makedirs(os.path.dirname(config_path()), exist_ok=True)
            with open(config_path(), "w", encoding="utf-8") as f:
                json.dump({"language": lang}, f)
        except OSError:
            pass


_missing = set()


def _one(key, fmt, lang):
    """El texto en singular, si la cantidad de la que habla es 1; si no, ``None``."""
    at, *texts = ONE.get(key, (0,))
    return texts[LANGUAGES.index(lang)] if texts and at < len(fmt) and str(fmt[at]) == "1" else None


def say(key, *fmt):
    """``tr`` con sus datos puestos, y en singular si toca."""
    text = _one(key, fmt, get_language()) or tr(key)
    return text.format(*fmt) if fmt else text


def tr(key):
    """Traduce ``key`` (texto en inglés) al idioma activo."""
    if get_language() == "es":
        value = ES.get(key)
        if value is None:
            _missing.add(key)
            return key
        return value
    return key


def missing_keys():
    return sorted(_missing)


class LocalizedMessage:
    """Mensaje con clave en inglés y argumentos de formato."""

    def __init__(self, key, *fmt):
        self.key = key
        self.fmt = fmt

    def __str__(self):
        return (_one(self.key, self.fmt, "en") or self.key).format(*self.fmt)

    def text(self):
        """En el idioma activo, también los mensajes que lleve dentro."""
        return say(self.key, *(v.text() if isinstance(v, LocalizedMessage) else v
                               for v in self.fmt))

    def __repr__(self):
        return "LocalizedMessage(%r, %r)" % (self.key, self.fmt)


class LocalizedError(Exception):
    def __init__(self, key, *fmt):
        self.message = LocalizedMessage(key, *fmt)
        super().__init__(str(self.message) if fmt else key)

    def text(self):
        return self.message.text()


def msg_text(m):
    """Texto traducido de un LocalizedMessage, LocalizedError o str."""
    if isinstance(m, (LocalizedMessage, LocalizedError)):
        return m.text()
    return tr(str(m))


def all_texts(key):
    """La cadena en todos los idiomas (para reconocer textos guardados)."""
    return tuple(t for t in (key, ES.get(key)) if t)


def localized(value):
    """Texto en el idioma activo de un ``dict`` ``{"en": ..., "es": ...}`` (los del catálogo de
    modelos) o de una cadena en inglés (se traduce con ``tr``)."""
    if value is None:
        return ""
    if isinstance(value, dict):
        lang = get_language()
        return value.get(lang) or value.get("en") or next(iter(value.values()), "")
    return tr(str(value))


# --------------------------------------------------------------------------
# Diccionario inglés -> español. Las claves son exactamente las cadenas usadas
# en el código (widgets y núcleo).
# --------------------------------------------------------------------------
ES = {
    "Cancelled.":
        "Cancelado.",
    "The engine closed unexpectedly ({}). Try again: it starts by itself.":
        "El motor se ha cerrado de forma inesperada ({}). Vuelve a intentarlo: arranca solo.",
    "The engine does not start.":
        "El motor no arranca.",
    "The model failed: {}":
        "El modelo ha fallado: {}",
    "Downloading the engine…":
        "Descargando el motor…",
    "Installing the engine…":
        "Instalando el motor…",
    "Checking the engine…":
        "Comprobando el motor…",
    "There is no engine yet for this system and version of Python ({}).":
        "Todavía no hay motor para este sistema y esta versión de Python ({}).",
    "The engine is damaged: repair it.":
        "El motor está dañado: repáralo.",
    "The engine is not installed.":
        "El motor no está instalado.",
    "The engine is in use now. Close what uses it and try again.":
        "El motor se está usando ahora. Cierra lo que lo usa y vuelve a intentarlo.",
    "The engine needs macOS {} or later.":
        "El motor necesita macOS {} o posterior.",
    "There is not enough free space: {} MB are needed.":
        "No hay espacio libre suficiente: hacen falta {} MB.",
    "The package {} is not valid.":
        "El paquete {} no es válido.",
    "The engine does not work on this computer: {}":
        "El motor no funciona en este ordenador: {}",
    "The engine could not be repaired: delete it and install it again.":
        "No se ha podido reparar el motor: bórralo y vuelve a instalarlo.",
    "Another Orange window is using the models folder. Try again in a moment.":
        "Otra ventana de Orange está usando la carpeta de modelos. Vuelve a intentarlo dentro "
        "de un momento.",
    "The server sent an answer that cannot be read.":
        "El servidor ha enviado una respuesta que no se puede leer.",
    "Too many requests to {} in a short time: try again in {} min.":
        "Demasiadas peticiones a {} en poco tiempo: vuelve a probar dentro de {} min.",
    "The server answered with error {}.":
        "El servidor ha respondido con el error {}.",
    "The connection was lost.":
        "Se ha perdido la conexión.",
    "Too many redirects.":
        "Demasiadas redirecciones.",
    "The author of this model asks for an account: get it from its page.":
        "El autor de este modelo pide una cuenta: consíguelo desde su página.",
    "No connection with {}.":
        "No hay conexión con {}.",
    "The downloaded file does not match its checksum.":
        "El fichero descargado no coincide con su huella.",
    "The address {} is not allowed.":
        "La dirección {} no está permitida.",
    "The file is larger than {} MB.":
        "El fichero ocupa más de {} MB.",
    "The server cannot continue this download. Delete it and start again.":
        "El servidor no puede continuar esta descarga. Bórrala y empieza de nuevo.",
    "The connection was lost. What was downloaded is kept: try again to continue.":
        "Se ha perdido la conexión. Lo descargado se conserva: vuelve a intentarlo para seguir.",
    "The size of {} is not the declared one.":
        "El tamaño de {} no es el declarado.",
    "There are no series.":
        "No hay series.",
    "This model cannot do that.":
        "Este modelo no puede hacer eso.",
    "The covariates of series {} do not match it.":
        "Las covariables de la serie {} no encajan con ella.",
    "The weights file is damaged.":
        "El fichero de pesos está dañado.",
    "{} is not the name of a model.":
        "{} no es el nombre de un modelo.",
    "{} is obtained by signing in with its authors.":
        "{} se consigue iniciando sesión con sus autores.",
    "The add-on does not know how to use {} yet.":
        "El add-on todavía no sabe usar {}.",
    "Install the engine before downloading {}.":
        "Instala el motor antes de descargar {}.",
    "{} is not a model for tables, series or images.":
        "{} no es un modelo para tablas, series o imágenes.",
    "{} does not offer its weights in a safe format.":
        "{} no ofrece sus pesos en un formato seguro.",
    "{} has no weights to download.":
        "{} no tiene pesos que descargar.",
    "Accept the terms of use of {} before downloading or importing it.":
        "Acepta las condiciones de uso de {} antes de descargarlo o importarlo.",
    "The file {} is not allowed in a model.":
        "El fichero {} no está permitido en un modelo.",
    "The description of the model is damaged.":
        "La descripción del modelo está dañada.",
    "This model needs a newer version of the add-on.":
        "Este modelo necesita una versión más nueva del add-on.",
    "There is no model version {}.":
        "No existe la versión de modelo {}.",
    "Validate this version before activating it.":
        "Valida esta versión antes de activarla.",
    "An evaluation needs its metrics and those of its reference.":
        "Una evaluación necesita sus métricas y las de su referencia.",
    "A downloaded model can only be active or archived.":
        "Un modelo descargado solo puede estar activo o archivado.",
    "{} needs this model: delete it first.":
        "{} necesita este modelo: bórralo antes.",
    "This version is active: before deleting it, activate another one or archive it.":
        "Esta versión está activa: antes de borrarla, activa otra o archívala.",
    "Its evaluations come from the imported file: evaluate it on this computer first.":
        "Sus evaluaciones vienen del fichero importado: evalúala antes en este ordenador.",
    "There is no earlier active version to go back to.":
        "No hay ninguna versión activa anterior a la que volver.",
    "This model is in use now in {}. Wait for it to finish, or stop it, and try again.":
        "Este modelo se está usando ahora en {}. Espera a que termine, o páralo, y vuelve a intentarlo.",
    "This model is in use now. Close what uses it and try again.":
        "Este modelo se está usando ahora. Cierra lo que lo usa y vuelve a intentarlo.",
    "The file {} of the model is missing. Download it again.":
        "Falta el fichero {} del modelo. Vuelve a descargarlo.",
    "Nothing was cleaned: the description of {} cannot be read.":
        "No se ha limpiado nada: no se puede leer la descripción de {}.",
    "This version needs the model {}: download it first.":
        "Esta versión necesita el modelo {}: descárgalo antes.",
    "The file is damaged or is not an exported model.":
        "El fichero está dañado o no es un modelo exportado.",
    "The file contains something that should not be there: {}.":
        "El fichero contiene algo que no debería estar: {}.",
    "The licence of this model ({}) does not let you share it: keep this file for your own use.":
        "La licencia de este modelo ({}) no permite compartirlo: guarda este fichero solo para "
        "tu uso.",
    "To use this file, the other computer needs the model {}.":
        "Para usar este fichero, el otro ordenador necesita el modelo {}.",
    "The file {} does not match its checksum.":
        "El fichero {} no coincide con su huella.",
    "These are not the original weights of {}.":
        "Estos no son los pesos originales de {}.",
    "This model has a restricted licence ({}): it also applies to whoever receives this file.":
        "Este modelo tiene una licencia restringida ({}): también obliga a quien reciba este "
        "fichero.",
    "The file {} of the model is damaged. Download it again.":
        "El fichero {} del modelo está dañado. Vuelve a descargarlo.",
    "Loading the model…":
        "Cargando el modelo…",
    "Computing…":
        "Calculando…",
    "This model does not work on the graphics card of this computer: choose where to run it again.":
        "Este modelo no funciona en la tarjeta gráfica de este ordenador: vuelve a elegir dónde "
        "calcular.",
    "This computer has no GPU that the engine can use.":
        "Este ordenador no tiene una GPU que el motor pueda usar.",
    "The GPU could not do it, so the processor was used.":
        "La GPU no ha podido hacerlo, así que se ha usado el procesador.",
    "The GPU has run out of memory: use the processor, or less data at once.":
        "La GPU se ha quedado sin memoria: usa el procesador, o menos datos a la vez.",
    "The weights file cannot be opened safely.":
        "El fichero de pesos no se puede abrir de forma segura.",
    "This model works best with at least {} rows, and there are {}.":
        "Este modelo funciona mejor con al menos {} filas, y hay {}.",
    "This model works best with up to {} rows, and there are {}.":
        "Este modelo funciona mejor con hasta {} filas, y hay {}.",
    "This model works best with up to {} columns, and there are {}.":
        "Este modelo funciona mejor con hasta {} columnas, y hay {}.",
    "This model works with up to {} classes, and there are {}.":
        "Este modelo funciona con hasta {} clases, y hay {}.",
    "This model only looks at the last {} steps, and there are {}.":
        "Este modelo solo mira los últimos {} pasos, y hay {}.",
    "This model works best with horizons of up to {} steps, and {} are asked for.":
        "Este modelo funciona mejor con horizontes de hasta {} pasos, y se piden {}.",
    "The model returned predictions that are not numbers.":
        "El modelo ha devuelto predicciones que no son números.",
    "The model returned probabilities that do not add up to 1.":
        "El modelo ha devuelto probabilidades que no suman 1.",
    "The option {} is not valid for this model.":
        "La opción {} no es válida para este modelo.",
    "There are no images.":
        "No hay imágenes.",
    "None of the images can be opened: {}":
        "No se puede abrir ninguna de las imágenes: {}",
    "The horizon must be at least 1.":
        "El horizonte debe ser al menos 1.",
    "The past values of a future covariate are missing.":
        "Faltan los valores pasados de una covariable futura.",
    "The quantiles must be between 0 and 1.":
        "Los cuantiles deben estar entre 0 y 1.",
    "This model was trained with quantiles from {} to {}: those outside use the nearest one.":
        "Este modelo se entrenó con cuantiles de {} a {}: los que quedan fuera usan el más "
        "cercano.",
    "Series {} is too short: it needs at least {} steps.":
        "La serie {} es demasiado corta: necesita al menos {} pasos.",
    "Series {} has no valid values.":
        "La serie {} no tiene valores válidos.",
    "At least two class names are needed.":
        "Hacen falta al menos dos nombres de clase.",
    "The library of the engine cannot open this version of the model.":
        "La biblioteca del motor no puede abrir esta versión del modelo.",
    "The training and test data do not match.":
        "Los datos de entrenamiento y de prueba no encajan.",
    "The data has no features.":
        "Los datos no tienen atributos.",
    "The model needs at least two rows with a known target.":
        "El modelo necesita al menos dos filas con el objetivo conocido.",
    "This model does not give prediction intervals.":
        "Este modelo no da intervalos de predicción.",
    "The training data has only one class, so it is always predicted.":
        "Los datos de entrenamiento solo tienen una clase, así que siempre se predice esa.",
    "{} needs one more part of the engine: install it first.":
        "{} necesita una parte más del motor: instálala antes.",
    "Its authors have changed {} since it was reviewed: update the add-on.":
        "Sus autores han cambiado {} desde que se revisó: actualiza el add-on.",
    "{} could not be obtained: {}":
        "No se ha podido conseguir {}: {}",
    "Waiting for you to sign in, in the browser…":
        "Esperando a que inicies sesión en el navegador…",
    "Downloading the model…":
        "Descargando el modelo…",
    "The file does not exist.":
        "El fichero no existe.",
    "The file cannot be read: it is protected.":
        "El fichero no se puede leer: está protegido.",
    "It is a folder, not an image.":
        "Es una carpeta, no una imagen.",
    "The image is too large: up to {} million pixels.":
        "La imagen es demasiado grande: hasta {} millones de píxeles.",
    "The engine cannot open this HEIC photo: convert it to JPEG, for example with Export in "
    "Preview.":
        "El motor no puede abrir esta foto HEIC: conviértela a JPEG, por ejemplo con Exportar en "
        "Vista Previa.",
    "It is not an image, or its format is not supported.":
        "No es una imagen, o su formato no se admite.",
    "The image is damaged: {}":
        "La imagen está dañada: {}",

    # - Foundation Evaluation -
    "Exponential smoothing": "Suavizado exponencial",
    "Gradient boosting (scikit-learn)": "Árboles potenciados (scikit-learn)",
    "Simple exponential smoothing": "Suavizado exponencial simple",
    "{} series are too short for this horizon and are left out: {}.":
        "{} series son demasiado cortas para este horizonte y quedan fuera: {}.",
    "{} series do not change before the steps to forecast and are left out: {}.":
        "{} series no cambian antes de los pasos que hay que pronosticar y quedan fuera: {}.",
    "That evaluation does not say how to repeat it.": "Esa evaluación no dice cómo repetirla.",
    "To evaluate a model, at least {} rows with a known target are needed, and there are {}.":
        "Para evaluar un modelo hacen falta al menos {} filas con el objetivo conocido, y hay {}.",
    "The target is the same in all the rows: there is nothing to predict.":
        "El objetivo es igual en todas las filas: no hay nada que predecir.",
    "In every cut, the rows to learn from have the same target: choose another way to divide the "
    "data.":
        "En todos los cortes, las filas de las que se aprende tienen el mismo objetivo: elige "
        "otra forma de dividir los datos.",
    "The series are too short to forecast {} steps: with the longest one, up to {} can be "
    "evaluated.":
        "Las series son demasiado cortas para pronosticar {} pasos: con la más larga se pueden "
        "evaluar hasta {}.",
    "{} is not for this kind of data.": "{} no es para este tipo de datos.",
    "Only a finished evaluation, with its reference, can be saved.":
        "Solo se puede guardar una evaluación terminada y con su referencia.",
    "The data is not the one of that evaluation: it has other columns.":
        "Los datos no son los de esa evaluación: tienen otras columnas.",
    "{} rows without a target are not used.": "No se usan {} filas sin objetivo.",
    "Measured with {} rows chosen at random out of {}.":
        "Medido con {} filas elegidas al azar de {}.",
    "All the rows are of the same group: they cannot be divided.":
        "Todas las filas son del mismo grupo: no se pueden dividir.",
    "{} cuts are left out for everyone: all their rows to learn from have the same target.":
        "{} cortes quedan fuera para todos: las filas de las que se aprende tienen el mismo "
        "objetivo.",
    "The series do not change: there is nothing to forecast.":
        "Las series no cambian: no hay nada que pronosticar.",
    "There is only room for {} of the {} origins.": "Solo hay sitio para {} de los {} orígenes.",
    "{} images cannot be used: {}.": "{} imágenes no se pueden usar: {}.",
    "There are only {} groups: the data is divided into {} parts.":
        "Solo hay {} grupos: los datos se dividen en {} partes.",
    "In {} of the {} cuts there are classes to predict that are not among the rows to learn from:"
    " nobody can get them right there.":
        "En {} de los {} cortes hay clases que predecir que no están en las filas de las que se "
        "aprende: ahí nadie puede acertarlas.",
    "The calculation failed: {}": "El cálculo ha fallado: {}",
    "Reading the images…": "Leyendo las imágenes…",
    "The target looks like the predictions of {}: its licence does not let you train other "
    "models with them.":
        "El objetivo parece ser lo que predice {}: su licencia no permite entrenar otros modelos "
        "con ello.",
    "The design is for another task: choose the one of the target in Model Designer.":
        "El diseño es para otra tarea: elige en Model Designer la del objetivo.",
    "To train a model, at least {} rows with a known target are needed, and there are {}.":
        "Para entrenar un modelo hacen falta al menos {} filas con el objetivo conocido, y hay {}.",
    "The validation data has too few rows with a known target: at least {} are needed, and there are "
    "{}.":
        "Los datos de validación tienen muy pocas filas con el objetivo conocido: hacen falta al menos "
        "{}, y hay {}.",
    "There are infinite or far too large values in: {}. Correct them, or remove those rows, to train.":
        "Hay valores infinitos o demasiado grandes en: {}. Corrígelos, o quita esas filas, para "
        "entrenar.",
    "There are infinite or far too large values in the validation data, in: {}. Correct them, or "
    "remove those rows, to train.":
        "Hay valores infinitos o demasiado grandes en los datos de validación, en: {}. Corrígelos, o "
        "quita esas filas, para entrenar.",
    "There are too few rows to train: {} to learn from and {} to decide when to stop. At least "
    "{} and {} are needed.":
        "Hay muy pocas filas para entrenar: {} para aprender y {} para decidir cuándo parar. "
        "Hacen falta al menos {} y {}.",
    "The rows to learn from have only one class.":
        "Las filas de las que se aprende son todas de la misma clase.",
    "The validation data has no known values of the target.":
        "Los datos de validación no tienen valores conocidos del objetivo.",
    "Connect the data to train the model with.":
        "Conecta los datos con los que entrenar el modelo.",
    "The series are too short, or do not change enough, to train with a horizon of {} steps: use "
    "a shorter one.":
        "Las series son demasiado cortas, o cambian muy poco, para entrenar con un horizonte de "
        "{} pasos: usa uno más corto.",
    "The rows cannot be set aside without breaking a group.":
        "No se pueden apartar filas sin partir un grupo.",
    "The model learns to learn from invented tables: your data is not used to train it, only to "
    "compare it at the end.":
        "El modelo aprende a aprender con tablas inventadas: tus datos no se usan para "
        "entrenarlo, solo para compararlo al final.",
    "{} series are too short or do not change, and are not used to train: {}.":
        "{} series son demasiado cortas o no cambian, y no se usan para entrenar: {}.",
    "There are fewer than three rows to learn from in: {}. The model will hardly learn them.":
        "Hay menos de tres filas de las que aprender en: {}. El modelo apenas las aprenderá.",
    "Without data, the model learns only from invented examples and is not compared with any "
    "other.":
        "Sin datos, el modelo aprende solo de ejemplos inventados y no se compara con ningún otro.",
    "{} learnt from {} of the {} steps to forecast here: any measure with them looks better than "
    "it is. Use the Held-out Data of Model Trainer.":
        "{} aprendió de {} de los {} pasos que aquí se pronostican: cualquier medida con ellos "
        "sale mejor de lo que es. Usa los datos apartados (Held-out Data) de Model Trainer.",
    "{} learnt from {} of these {} rows: any measure with them looks better than it is. Use the "
    "Held-out Data of Model Trainer.":
        "{} aprendió de {} de estas {} filas: cualquier medida con ellas sale mejor de lo que "
        "es. Usa los datos apartados (Held-out Data) de Model Trainer.",
    "It is not possible to know whether {} learnt from these rows: many are repeated, or columns "
    "are missing. To measure it, use the Held-out Data of Model Trainer.":
        "No se puede saber si {} aprendió de estas filas: hay muchas repetidas, o faltan "
        "columnas. Para medirlo, usa los datos apartados (Held-out Data) de Model Trainer.",
    "It has only been evaluated with rows it learnt from: evaluate it with others, such as the "
    "Held-out Data of Model Trainer.":
        "Solo se ha evaluado con filas de las que aprendió: evalúala con otras, como los datos "
        "apartados (Held-out Data) de Model Trainer.",
    "The design is damaged.": "El diseño está dañado.",
    "The width ({}) has to be a multiple of the attention heads ({}).":
        "La anchura ({}) tiene que ser múltiplo de las cabezas de atención ({}).",
    "The side of the image ({}) has to be a multiple of the side of a piece ({}).":
        "El lado de la imagen ({}) tiene que ser múltiplo del lado de un trozo ({}).",
    "It has {} million parameters, too many to train it from scratch on a personal computer: up "
    "to {}.":
        "Tiene {} millones de parámetros, demasiados para entrenarlo desde cero en un ordenador "
        "personal: hasta {}.",
    "This design needs a newer version of the add-on.":
        "Este diseño necesita una versión más nueva del add-on.",
    "This training needs about {} GB of memory, and on this computer it can use {}. Use less "
    "data at each step, or a smaller model.":
        "Este entrenamiento necesita unos {} GB de memoria, y en este ordenador puede usar {}. "
        "Usa menos datos en cada paso, o un modelo más pequeño.",
    "The value of {} is not valid: it has to be between {} and {}.":
        "El valor de {} no vale: tiene que estar entre {} y {}.",
    "The training {} starts from this model and has not finished: finish it or remove it first.":
        "El entrenamiento {} parte de este modelo y no ha terminado: acábalo o bórralo antes.",
    "{} cannot be adjusted yet: its authors have not published how to do it. Chronos-2 can be "
    "adjusted.":
        "{} todavía no se puede ajustar: sus autores no han publicado cómo hacerlo. Chronos-2 sí "
        "se puede.",
    "{} cannot be adjusted here: its licence limits what can be made with it, and this add-on "
    "only adjusts models that allow it plainly. TabICL can be adjusted.":
        "{} no se puede ajustar aquí: su licencia limita lo que se puede hacer con él, y este "
        "add-on solo ajusta modelos que lo permiten con claridad. TabICL sí se puede.",
    "This add-on cannot adjust {} yet.": "Este add-on todavía no sabe ajustar {}.",
    "{} is not on this computer: get it in Model Explorer.":
        "{} no está en este ordenador: consíguelo en Model Explorer.",
    "Training…": "Entrenando…",
    "The training became unstable at step {}: it keeps the best model from before.":
        "El entrenamiento se ha descontrolado en el paso {}: se queda con el mejor modelo de "
        "antes.",
    "The model cannot be measured with the validation data before training it.":
        "El modelo no se puede medir con los datos de validación antes de entrenarlo.",
    "The training became unstable at step {}: try a lower learning rate.":
        "El entrenamiento se ha descontrolado en el paso {}: prueba con un ritmo de aprendizaje "
        "más bajo.",
    "This training is running now{}: pause it first.":
        "Este entrenamiento está en marcha{}: páusalo antes.",
    "The progress could not be saved ({}). The training goes on and will try again.":
        "No se ha podido guardar lo que lleva ({}). El entrenamiento sigue y volverá a intentarlo.",
    "The training has stopped, but its progress could not be saved ({}). It will go on from step "
    "{}.":
        "El entrenamiento se ha parado, pero no se ha podido guardar lo que llevaba ({}). "
        "Seguirá desde el paso {}.",
    "This training is already running in another window.":
        "Este entrenamiento ya está en marcha en otra ventana.",
    "This training was started on a graphics card that is not available now.":
        "Este entrenamiento se empezó en una tarjeta gráfica que ahora no está disponible.",
    "The training does not fit in the memory of the graphics card set aside for it. Use less "
    "data at each step, or a smaller model.":
        "El entrenamiento no cabe en la memoria de la tarjeta gráfica reservada para él. Usa "
        "menos datos en cada paso, o un modelo más pequeño.",
    "This model cannot be adjusted.": "Este modelo no se puede ajustar.",
    "The series are too short to train with a horizon of {} steps: use a shorter one.":
        "Las series son demasiado cortas para entrenar con un horizonte de {} pasos: usa uno más "
        "corto.",
    "The validation series are too short to measure a horizon of {} steps.":
        "Las series de validación son demasiado cortas para medir un horizonte de {} pasos.",
    "The validation series do not change: there is nothing to forecast.":
        "Las series de validación no cambian: no hay nada que pronosticar.",
    "The synthetic tables are not ready: there may be too much work on this computer.":
        "Las tablas inventadas no están listas: puede que este ordenador tenga demasiado trabajo.",
    "The description of the model asks for sizes that make no sense.":
        "La descripción del modelo pide tamaños sin sentido.",
    "The adjustment does not match its base model.": "El ajuste no corresponde a su modelo base.",
    "To go on training a version, use the same way of adjusting it: the same layers and the same "
    "size.":
        "Para seguir entrenando una versión, usa la misma forma de ajustarla: las mismas capas y "
        "el mismo tamaño.",
    "Input": "Entrada",
    "Output": "Salida",
    "Representation": "Representación",
    "Width": "Anchura",
    "Attention heads": "Cabezas de atención",
    "Layers": "Capas",
    "Image side": "Lado de la imagen",
    "Steps per piece": "Pasos por trozo",
    "Blocks per stage": "Bloques por etapa",
    "Piece side": "Lado del trozo",
    "Table transformer": "Transformer de tablas",
    "Series transformer": "Transformer de series",
    "Convolutional network": "Red convolucional",
    "Image transformer": "Transformer de imágenes",
    "Turns every cell and the known target into numbers":
        "Convierte cada celda y el objetivo conocido en números",
    "Within each column": "Dentro de cada columna",
    "Compares each value with the others of its column":
        "Compara cada valor con los demás de su columna",
    "Within each row": "Dentro de cada fila",
    "Combines the columns of each row": "Combina las columnas de cada fila",
    "Between rows": "Entre filas",
    "Compares each new row with the rows it learns from":
        "Compara cada fila nueva con las filas de las que aprende",
    "Gives the probability of each class": "Da la probabilidad de cada clase",
    "Gives the likely values": "Da los valores probables",
    "Cuts the series into pieces and turns them into numbers":
        "Corta la serie en trozos y los convierte en números",
    "Attention over time": "Atención en el tiempo",
    "Compares each piece with those before and after it":
        "Compara cada trozo con los de antes y los de después",
    "Gives the likely values of each step to come":
        "Da los valores probables de cada paso que viene",
    "Cuts the image into square pieces and turns them into numbers":
        "Corta la imagen en trozos cuadrados y los convierte en números",
    "Attention between pieces": "Atención entre trozos",
    "Compares each piece with all the others": "Compara cada trozo con todos los demás",
    "Sums up the image in {} numbers": "Resume la imagen en {} números",
    "Looks for edges and colours": "Busca bordes y colores",
    "Stage {}": "Etapa {}",
    "Looks for small shapes": "Busca formas pequeñas",
    "Looks for larger shapes, in an image half the size":
        "Busca formas mayores, en una imagen de la mitad de tamaño",
    "Steps": "Pasos",
    "Learning rate": "Ritmo de aprendizaje",
    "Batch size": "Tamaño del lote",
    "Rows per step": "Filas por paso",
    "Steps it looks back at": "Pasos de atrás que mira",
    "Measure every": "Medir cada",
    "Patience": "Paciencia",
    "This training has just finished in another window: start it again to see its result.":
        "Este entrenamiento acaba de terminar en otra ventana: vuelve a lanzarlo para ver su "
        "resultado.",
    "{} trainings are already running on this computer: wait for one to finish, or pause it.":
        "Ya hay {} entrenamientos en marcha en este equipo: espera a que acabe uno, o ponlo en "
        "pausa.",
    "All the rows of the validation data are also in the data: use different ones, or disconnect "
    "it.":
        "Todas las filas de los datos de validación están también en los datos: usa otras, o "
        "desconéctalos.",
    "The data has no columns to learn from.": "Los datos no tienen columnas de las que aprender.",
    "{} rows of the validation data are also in the data, and are not used to decide when to stop.":
        "{} filas de los datos de validación están también en los datos, y no se usan para "
        "decidir cuándo parar.",
    "The downloaded model": "El modelo descargado",
    "Keeps what it learnt: its numbers do not change":
        "Conserva lo que aprendió: sus números no cambian",
    "Small adjustments": "Pequeños ajustes",
    "A few numbers next to its attention layers: the only ones that learn":
        "Unos pocos números junto a sus capas de atención: los únicos que aprenden",
    "Size of the adjustments": "Tamaño de los ajustes",
    "Last layers": "Últimas capas",
    "The only ones that learn": "Las únicas que aprenden",
}

from .i18n_es import ES as _ES_UI  # noqa: E402

ES.update(_ES_UI)

# Con un solo elemento: ``{texto: (qué dato es la cantidad, en inglés, en español)}``.
ONE = {
    "This model works best with at least {} rows, and there are {}.": (
        1, "This model works best with at least {} rows, and there is {}.",
        "Este modelo funciona mejor con al menos {} filas, y hay {}."),
    "To evaluate a model, at least {} rows with a known target are needed, and there are {}.": (
        1, "To evaluate a model, at least {} rows with a known target are needed, and there is {}.",
        "Para evaluar un modelo hacen falta al menos {} filas con el objetivo conocido, y hay {}."),
    "To train a model, at least {} rows with a known target are needed, and there are {}.": (
        1, "To train a model, at least {} rows with a known target are needed, and there is {}.",
        "Para entrenar un modelo hacen falta al menos {} filas con el objetivo conocido, y hay {}."),
    "The validation data has too few rows with a known target: at least {} are needed, and there are "
    "{}.": (
        1, "The validation data has too few rows with a known target: at least {} are needed, and "
        "there is {}.",
        "Los datos de validación tienen muy pocas filas con el objetivo conocido: hacen falta al menos "
        "{}, y hay {}."),
    "The series are too short to forecast {} steps: with the longest one, up to {} can be evaluated.": (
        0, "The series are too short to forecast {} step: with the longest one, up to {} can be evaluated.",
        "Las series son demasiado cortas para pronosticar {} paso: con la más larga se pueden evaluar "
        "hasta {}."),
    "{} series are too short for this horizon and are left out: {}.": (
        0, "{} series is too short for this horizon and is left out: {}.",
        "{} serie es demasiado corta para este horizonte y queda fuera: {}."),
    "{} series do not change before the steps to forecast and are left out: {}.": (
        0, "{} series does not change before the steps to forecast and is left out: {}.",
        "{} serie no cambia antes de los pasos que hay que pronosticar y queda fuera: {}."),
    "{} series have fewer than {} values and are left out: {}": (
        0, "{} series has fewer than {} values and is left out: {}",
        "{} serie tiene menos de {} valores y se queda fuera: {}"),
    "{} images cannot be used: {}.": (
        0, "{} image cannot be used: {}.", "{} imagen no se puede usar: {}."),
    "{} images cannot be used: {}. Remove them, for example with Foundation Embeddings.": (
        0, "{} image cannot be used: {}. Remove it, for example with Foundation Embeddings.",
        "{} imagen no se puede usar: {}. Quítala, por ejemplo con Foundation Embeddings."),
    "{} images cannot be used and are left out: {}.": (
        0, "{} image cannot be used and is left out: {}.",
        "{} imagen no se puede usar y se queda fuera: {}."),
    "{} cuts are left out for everyone: all their rows to learn from have the same target.": (
        0, "{} cut is left out for everyone: all its rows to learn from have the same target.",
        "{} corte queda fuera para todos: las filas de las que se aprende tienen el mismo objetivo."),
    "In {} of the {} cuts there are classes to predict that are not among the rows to learn from: "
    "nobody can get them right there.": (
        1, "In the only cut there are classes to predict that are not among the rows to learn from: "
        "nobody can get them right there.",
        "En el único corte hay clases que predecir que no están en las filas de las que se aprende: "
        "ahí nadie puede acertarlas."),
    "{} rows without a target are not used.": (
        0, "{} row without a target is not used.", "No se usa {} fila sin objetivo."),
    "{} rows without a value in {} are not used.": (
        0, "{} row without a value in {} is not used.", "{} fila sin valor en {} no se usa."),
    "{} rows without a time are not used.": (
        0, "{} row without a time is not used.", "{} fila sin tiempo no se usa."),
    "{} rows repeat a moment of time: the last one of each is used.": (
        0, "{} row repeats a moment of time: the last one is used.",
        "{} fila repite un instante: se usa la última."),
    "{} steps are missing in the data: the model sees them as gaps.": (
        0, "{} step is missing in the data: the model sees it as a gap.",
        "Falta {} paso en los datos: el modelo lo ve como un hueco."),
    "{} is missing in {} of the {} steps ahead: only its past is used.": (
        2, "{} is missing in the step ahead: only its past is used.",
        "{} falta en el paso siguiente: solo se usa su pasado."),
    "The last {} steps of each series are hidden and then forecast.": (
        0, "The last step of each series is hidden and then forecast.",
        "Se esconde el último paso de cada serie y se pronostica."),
    "{} rows": (0, "{} row", "{} fila"),
    "{} series": (0, "{} series", "{} serie"),
    "{} cuts": (0, "{} cut", "{} corte"),
    "{} calculations left.": (0, "{} calculation left.", "Queda {} cálculo."),
    "Each figure is the average of the cuts ({} finished, with {}). The best one, in green.": (
        0, "The figures are those of the only cut finished, with {1}. The best one, in green.",
        "Las cifras son las del único corte terminado, con {1}. La mejor, en verde."),
    "Tried with {} of {} series.": (1, "Tried with {} of {} series.", "Probado con {} de {} serie."),
    "From the data connected: {} rows": (
        0, "From the data connected: {} row", "De los datos conectados: {} fila"),
    "{} images, {} columns.": (0, "{} image, {} columns.", "{} imagen, {} columnas."),
    "{} rows of {} predicted as {} ({})": (
        0, "{} row of {} predicted as {} ({})", "{} fila de {} predicha como {} ({})"),
    "{} smaller blocks": (0, "{} smaller block", "{} bloque más pequeño"),
    "Repaired: {} packages.": (0, "Repaired: {} package.", "Reparado: {} paquete."),
    "{} of the {} models fetched.": (
        1, "{} of {} model fetched.", "{} de {} modelo traído."),
    "{} of the models shown can use them.": (
        0, "{} of the models shown can use them.", "{} de los modelos que se ven los admite."),
    "{} versions cannot be read, and nothing of theirs is deleted: {}": (
        0, "{} version cannot be read, and nothing of it is deleted: {}",
        "{} versión no se puede leer, y no se borra nada suyo: {}"),
    "Its {} evaluations and its notes are lost.": (
        0, "Its evaluation and its notes are lost.", "Se pierden su evaluación y sus notas."),
    "{} more details are the same.": (
        0, "{} more detail is the same.", "Hay {} dato más que es igual."),
    "The series are too short, or do not change enough, to train with a horizon of {} steps: use "
    "a shorter one.": (
        0, "The series are too short, or do not change enough, to train with a horizon of {} step.",
        "Las series son demasiado cortas, o cambian muy poco, para entrenar con un horizonte de "
        "{} paso."),
    "{} series are too short or do not change, and are not used to train: {}.": (
        0, "{} series is too short or does not change, and is not used to train: {}.",
        "{} serie es demasiado corta o no cambia, y no se usa para entrenar: {}."),
    "{} learnt from {} of the {} steps to forecast here: any measure with them looks better than "
    "it is. Use the Held-out Data of Model Trainer.": (
        2, "{} learnt from {} of {} step to forecast here: any measure with it looks better than it "
        "is. Use the Held-out Data of Model Trainer.",
        "{} aprendió de {} de {} paso que aquí se pronostica: cualquier medida con él sale mejor "
        "de lo que es. Usa los datos apartados (Held-out Data) de Model Trainer."),
    "{} learnt from {} of these {} rows: any measure with them looks better than it is. Use the "
    "Held-out Data of Model Trainer.": (
        2, "{} learnt from {} of {} row: any measure with it looks better than it is. Use the "
        "Held-out Data of Model Trainer.",
        "{} aprendió de {} de {} fila: cualquier medida con ella sale mejor de lo que es. Usa "
        "los datos apartados (Held-out Data) de Model Trainer."),
    "The series are too short to train with a horizon of {} steps: use a shorter one.": (
        0, "The series are too short to train with a horizon of {} step.",
        "Las series son demasiado cortas para entrenar con un horizonte de {} paso."),
    "The validation series are too short to measure a horizon of {} steps.": (
        0, "The validation series are too short to measure a horizon of {} step.",
        "Las series de validación son demasiado cortas para medir un horizonte de {} paso."),
    "{} steps per second": (
        0, "{} step per second",
        "{} paso por segundo"),
    "{} rows of the validation data are also in the data, and are not used to decide when to "
    "stop.": (
        0, "One row of the validation data is also in the data, and is not used to decide when to "
        "stop.",
        "Una fila de los datos de validación está también en los datos, y no se usa para decidir "
        "cuándo parar."),
}
