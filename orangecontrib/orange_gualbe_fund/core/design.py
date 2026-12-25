# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Qué se va a entrenar: un modelo propio descrito por bloques, o el ajuste de otro.

Un ``Design`` son unos pocos números enteros dentro de sus límites y, si es un ajuste, la
referencia a su modelo. No lleva código ni rutas: se puede abrir uno ajeno sin peligro. Las
arquitecturas propias son las de familias que el add-on ya sabe usar, en pequeño: por eso lo que se
entrene funciona en todo lo demás sin añadir nada.

Los parámetros salen de una fórmula, y así se puede diseñar sin tener el motor instalado.
``assets/verificar_motor.py`` la contrasta con las redes de verdad.
"""
from dataclasses import dataclass, field, replace

from ..i18n import LocalizedMessage
from .adapters.base import ModelError
from .catalog import CLASSIFICATION, EMBEDDING, FORECAST, IMAGE, REGRESSION, SERIES, TABLE
from .reference import ModelRef

FORMAT = 1
SCRATCH, LORA, LAST = MODES = ("scratch", "lora", "last")
SIZES = ("mini", "small", "medium")
RANKS = (2, 4, 8, 16, 32)
MAX_PARAMETERS = 30_000_000        # más no se puede entrenar desde cero en un ordenador personal
CLASSES, QUANTILES = 10, 999       # los de TabICL
SERIES_QUANTILES = (.01, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99)
COLUMNS = 20                       # columnas de las tablas inventadas
PIECES = 64                        # trozos que mira, como mucho, un modelo de series propio
STAGES = 4                         # las de una red convolucional: timm no admite menos


@dataclass(frozen=True)
class Field:
    """Un número que se puede cambiar, y entre cuáles."""
    key: str
    name: str                      # en inglés: lo traduce la interfaz
    choices: tuple
    unit: str = ""


@dataclass(frozen=True)
class Block:
    """Un trozo de la red, para dibujarlo."""
    key: str
    name: str
    does: str                      # qué hace, en una frase
    parameters: int = 0
    repeats: int = 1
    fields: tuple = ()


@dataclass(frozen=True)
class Kind:
    """Una arquitectura que se puede entrenar desde cero."""
    key: str
    data: str
    name: str
    adapter: str
    tasks: tuple
    sizes: dict                    # tamaño -> valores
    fields: tuple

    def field(self, key):
        return next(f for f in self.fields if f.key == key)


def _f(key, name, *choices, unit=""):
    return Field(key, name, choices, unit)


_WIDTH = _f("width", "Width", 32, 48, 64, 96, 128, 192, 256)
_HEADS = _f("heads", "Attention heads", 2, 3, 4, 6, 8)
_IMAGE = _f("size", "Image side", 32, 48, 64, 96, 128, 160, unit="px")
KINDS = {k.key: k for k in (
    Kind("table", TABLE, "Table transformer", "tabicl", (CLASSIFICATION, REGRESSION), {
        "mini": dict(width=64, heads=4, columns=2, rows=2, context=4),
        "small": dict(width=96, heads=4, columns=2, rows=2, context=6),
        "medium": dict(width=128, heads=8, columns=3, rows=3, context=8)}, (
        _WIDTH, _HEADS, _f("columns", "Layers", 1, 2, 3, 4), _f("rows", "Layers", 1, 2, 3, 4),
        _f("context", "Layers", 1, 2, 3, 4, 6, 8, 10, 12))),
    Kind("series", SERIES, "Series transformer", "chronos", (FORECAST, EMBEDDING), {
        "mini": dict(width=128, heads=4, patch=16, layers=3),
        "small": dict(width=192, heads=4, patch=16, layers=4),
        "medium": dict(width=256, heads=8, patch=16, layers=6)}, (
        _f("width", "Width", 64, 96, 128, 192, 256, 384), _HEADS,
        _f("patch", "Steps per piece", 4, 8, 16, 32), _f("layers", "Layers", 1, 2, 3, 4, 6, 8))),
    Kind("convolution", IMAGE, "Convolutional network", "timm", (EMBEDDING,), {
        "mini": dict(size=64, width=16, blocks=1),
        "small": dict(size=64, width=32, blocks=1),
        "medium": dict(size=96, width=48, blocks=2)}, (
        _IMAGE, _f("width", "Width", 8, 16, 24, 32, 48, 64), _f("blocks", "Blocks per stage", 1, 2, 3))),
    Kind("transformer", IMAGE, "Image transformer", "timm", (EMBEDDING,), {
        "mini": dict(size=64, patch=8, width=96, heads=4, layers=4),
        "small": dict(size=64, patch=8, width=192, heads=4, layers=6),
        "medium": dict(size=96, patch=8, width=256, heads=8, layers=8)}, (
        _IMAGE, _f("patch", "Piece side", 4, 8, 12, 16, unit="px"), _f(
            "width", "Width", 48, 64, 96, 128, 192, 256, 384), _HEADS,
        _f("layers", "Layers", 1, 2, 3, 4, 6, 8, 10, 12))))}


@dataclass(frozen=True)
class Design:
    name: str
    mode: str
    kind: str = ""                 # arquitectura, si es desde cero
    task: str = ""                 # tablas: para qué se entrena; vacío, lo que digan los datos
    values: dict = field(default_factory=dict)
    base: ModelRef = None          # modelo del que se parte, si es un ajuste
    rank: int = 8

    @classmethod
    def new(cls, kind, size="mini", task="", name=""):
        k = KINDS[kind]
        return cls(name or "My model", SCRATCH, kind, task or k.tasks[0] if k.data == TABLE else "",
                   dict(k.sizes[size]))

    @classmethod
    def tune(cls, ref, mode=LORA, rank=8, name=""):
        return cls(name or "%s (adjusted)" % ref.name[:180], mode, base=ref, rank=rank)

    @property
    def data(self):
        return self.base.data if self.base is not None else KINDS[self.kind].data

    @property
    def size(self):
        """``mini``, ``small`` o ``medium``; vacío si se ha cambiado algo."""
        if self.base is not None:
            return ""
        return next((s for s, v in KINDS[self.kind].sizes.items() if v == self.values), "")

    @property
    def tasks(self):
        """Lo que sabrá hacer el modelo que salga."""
        if self.base is not None:
            return self.base.tasks
        return (self.task,) if self.data == TABLE else KINDS[self.kind].tasks

    def change(self, **values):
        if self.base is not None:
            return replace(self, **values)          # solo tiene ``rank``
        return replace(self, values={**self.values, **values})

    # -- la red --------------------------------------------------------------------------

    def blocks(self):
        """De la entrada a la salida. En un ajuste, qué se queda como estaba y qué aprende."""
        if self.base is not None:
            return [Block("base", "The downloaded model", "Keeps what it learnt: its numbers do not "
                          "change"), _LORA if self.mode == LORA else _LAST]
        return _BLOCKS[self.kind](self.values, self.task)

    @property
    def parameters(self):
        return sum(b.parameters for b in self.blocks())

    @property
    def bytes(self):
        """Lo que ocuparán sus pesos."""
        return 4 * self.parameters

    def problems(self):
        """``LocalizedMessage`` de lo que no cuadra: con alguno no se puede entrenar."""
        if self.base is not None:
            return []
        v, out = self.values, []
        if "heads" in v and v["width"] % v["heads"]:
            out.append(LocalizedMessage("The width ({}) has to be a multiple of the attention heads "
                                        "({}).", v["width"], v["heads"]))
        if self.kind == "transformer" and v["size"] % v["patch"]:
            out.append(LocalizedMessage("The side of the image ({}) has to be a multiple of the side "
                                        "of a piece ({}).", v["size"], v["patch"]))
        if self.parameters > MAX_PARAMETERS:
            out.append(LocalizedMessage("It has {} million parameters, too many to train it from "
                                        "scratch on a personal computer: up to {}.",
                                        round(self.parameters / 1e6), MAX_PARAMETERS // 10 ** 6))
        return out

    def config(self):
        """La configuración que entiende la biblioteca de su familia."""
        return _CONFIGS[self.kind](self.values, self.task)

    @property
    def adapter(self):
        return KINDS[self.kind].adapter

    @property
    def options(self):
        return {"generation": 2} if self.kind == "series" else {}

    # -- guardar -------------------------------------------------------------------------

    def to_dict(self):
        return {"format": FORMAT, "name": self.name, "mode": self.mode, "kind": self.kind,
                "task": self.task, "values": dict(self.values), "rank": self.rank,
                "base": self.base.to_dict() if self.base is not None else None}

    @classmethod
    def from_dict(cls, d):
        """``ModelError`` si no se entiende o se sale de los límites: puede venir de cualquiera."""
        wrong = ModelError("The design is damaged.")
        try:
            if d["format"] > FORMAT:
                raise ModelError("This design needs a newer version of the add-on.")
            name, mode, kind = d["name"], d["mode"], d["kind"]
            if not isinstance(name, str) or not 0 < len(name) <= 200 or mode not in MODES:
                raise wrong
            if mode != SCRATCH:
                ref = ModelRef.from_dict(d["base"])
                if ref is None or d["rank"] not in RANKS:
                    raise wrong
                return cls(name, mode, base=ref, rank=d["rank"])
            k = KINDS[kind]
            values = {f.key: d["values"][f.key] for f in k.fields}
            if any(type(values[f.key]) is not int or values[f.key] not in f.choices
                   for f in k.fields) or (k.data == TABLE) != (d["task"] in k.tasks):
                raise wrong
            return cls(name, mode, kind, d["task"] if k.data == TABLE else "", values)
        except (KeyError, TypeError, AttributeError) as e:
            raise wrong from e


_LORA = Block("lora", "Small adjustments", "A few numbers next to its attention layers: the only "
              "ones that learn", fields=(Field("rank", "Size of the adjustments", RANKS),))
_LAST = Block("last", "Last layers", "The only ones that learn")


# -- parámetros por bloque -----------------------------------------------------------------------

def _attention(d):
    """Una capa de atención de TabICL, con lo que lleva detrás."""
    return 8 * d * d + 11 * d


def _scale(d, heads):
    """Lo que ajusta la atención al número de filas."""
    return 192 + 65 * d + 129 * (d // heads)


def _table(v, task):
    e, h, two = v["width"], v["heads"], 2
    d, out = two * e, CLASSES if task == CLASSIFICATION else QUANTILES
    seen = CLASSES if task == CLASSIFICATION else 1
    names = {k: next(f for f in KINDS["table"].fields if f.key == k)
             for k in ("width", "heads", "columns", "rows", "context")}
    return [
        Block("input", "Input", "Turns every cell and the known target into numbers",
              4 * e + (seen + 1) * e, fields=(names["width"], names["heads"])),
        Block("columns", "Within each column", "Compares each value with the others of its column",
              v["columns"] * (32 * e + 2 * _attention(e) + _scale(e, h)), v["columns"],
              (names["columns"],)),
        Block("rows", "Within each row", "Combines the columns of each row",
              two * e + v["rows"] * _attention(e) + 2 * e + e // h // 2, v["rows"],
              (names["rows"],)),
        Block("context", "Between rows", "Compares each new row with the rows it learns from",
              v["context"] * (_attention(d) + _scale(d, h)) + 2 * d + (seen + 1) * d, v["context"],
              (names["context"],)),
        Block("output", "Output", "Gives the probability of each class" if task == CLASSIFICATION
              else "Gives the likely values", 2 * d * d + 2 * d + (2 * d + 1) * out)]


def _table_config(v, task):
    out = dict(embed_dim=v["width"], col_num_blocks=v["columns"], col_nhead=v["heads"],
               col_num_inds=32, row_num_blocks=v["rows"], row_nhead=v["heads"], row_num_cls=2,
               row_rope_interleaved=False, icl_num_blocks=v["context"], icl_nhead=v["heads"])
    if task == CLASSIFICATION:
        return dict(out, max_classes=CLASSES)
    return dict(out, max_classes=0, num_quantiles=QUANTILES)


def _bridge(a, inside, b):
    return (a + 1) * inside + (inside + 1) * b + (a + 1) * b


def _series(v, _):
    d, p, k = v["width"], v["patch"], KINDS["series"]
    inside = 4 * d
    return [
        Block("input", "Input", "Cuts the series into pieces and turns them into numbers",
              2 * d + _bridge(3 * p, inside, d), fields=(k.field("patch"), k.field("width"),
                                                         k.field("heads"))),
        Block("layers", "Attention over time", "Compares each piece with those before and after it",
              v["layers"] * (2 * (4 * d * d + d) + 2 * d * inside + d) + d, v["layers"],
              (k.field("layers"),)),
        Block("output", "Output", "Gives the likely values of each step to come",
              _bridge(d, inside, len(SERIES_QUANTILES) * p))]


def _series_config(v, _):
    d, p = v["width"], v["patch"]
    return {"architectures": ["Chronos2Model"], "chronos_pipeline_class": "Chronos2Pipeline",
            "model_type": "t5", "d_model": d, "d_kv": d // v["heads"], "d_ff": 4 * d,
            "num_layers": v["layers"], "num_heads": v["heads"], "dropout_rate": .1,
            "feed_forward_proj": "relu", "initializer_factor": .05, "layer_norm_epsilon": 1e-6,
            "vocab_size": 2, "pad_token_id": 0, "rope_theta": 10000.,
            "chronos_config": {
                "context_length": PIECES * p, "input_patch_size": p, "input_patch_stride": p,
                "output_patch_size": p, "max_output_patches": 32, "time_encoding_scale": 64 * p,
                "quantiles": list(SERIES_QUANTILES), "use_arcsinh": True, "use_reg_token": True}}


def _transformer(v, _):
    d, p, k = v["width"], v["patch"], KINDS["transformer"]
    return [
        Block("input", "Input", "Cuts the image into square pieces and turns them into numbers",
              (3 * p * p + 1) * d + ((v["size"] // p) ** 2 + 2) * d,
              fields=tuple(k.field(n) for n in ("size", "patch", "width", "heads"))),
        Block("layers", "Attention between pieces", "Compares each piece with all the others",
              v["layers"] * (12 * d * d + 13 * d), v["layers"], (k.field("layers"),)),
        Block("output", "Representation", "Sums up the image in {} numbers", 2 * d)]


def _photo(size):
    return {"input_size": [3, size, size], "mean": [.5] * 3, "std": [.5] * 3, "crop_pct": 1.,
            "interpolation": "bicubic", "crop_mode": "squash", "num_classes": 0}


def _transformer_config(v, _):
    return {"architecture": "vit_tiny_patch16_224", "num_classes": 0, "pretrained_cfg": _photo(
        v["size"]), "model_args": {
            "img_size": v["size"], "patch_size": v["patch"], "embed_dim": v["width"],
            "depth": v["layers"], "num_heads": v["heads"]}}


def _widths(v):
    return [v["width"] * 2 ** i for i in range(STAGES)]


def _convolution(v, _):
    k, first = KINDS["convolution"], 64
    out = [Block("input", "Input", "Looks for edges and colours", 9 * 3 * 32 + 64 + 9 * 32 * 32 + 64
                 + 9 * 32 * 64 + 128,
                 fields=(k.field("size"), k.field("width"), k.field("blocks")))]
    before = first
    for i, w in enumerate(_widths(v)):
        total = 0
        for j in range(v["blocks"]):
            total += 9 * before * w + 9 * w * w + 4 * w
            if j == 0 and (i or before != w):
                total += before * w + 2 * w
            before = w
        out.append(Block("stage%d" % (i + 1), "Stage {}", "Looks for larger shapes, in an image half "
                         "the size" if i else "Looks for small shapes", total, v["blocks"]))
    out.append(Block("output", "Representation", "Sums up the image in {} numbers"))
    return out


def _convolution_config(v, _):
    return {"architecture": "resnet18", "num_classes": 0, "pretrained_cfg": _photo(v["size"]),
            "model_args": {"layers": [v["blocks"]] * STAGES, "channels": _widths(v),
                           "stem_type": "deep", "stem_width": 32}}


_BLOCKS = {"table": _table, "series": _series, "transformer": _transformer,
           "convolution": _convolution}
_CONFIGS = {"table": _table_config, "series": _series_config, "transformer": _transformer_config,
            "convolution": _convolution_config}
