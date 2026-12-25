# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Cabecera de un fichero safetensors: capas y parámetros sin leer los pesos.

El formato es: 8 bytes con el tamaño de la cabecera, la cabecera en JSON y los datos. Con el
principio del fichero basta, así que sirve también para uno que no se ha descargado.
"""
import json
import re
import struct
from dataclasses import dataclass, field

from ..i18n import LocalizedError

MAX_HEADER = 32 << 20
BITS = {"BOOL": 8, "U8": 8, "I8": 8, "F8_E5M2": 8, "F8_E4M3": 8, "I16": 16, "U16": 16,
        "F16": 16, "BF16": 16, "I32": 32, "U32": 32, "F32": 32, "F64": 64, "I64": 64,
        "U64": 64, "C64": 64, "F4": 4}


class WeightsError(LocalizedError):
    """El fichero de pesos no se puede leer."""


@dataclass(frozen=True)
class Tensor:
    name: str
    dtype: str
    shape: tuple
    bytes: int

    @property
    def parameters(self):
        n = 1
        for d in self.shape:
            n *= d
        return n


@dataclass(frozen=True)
class Block:
    """Un trozo del modelo: ``encoder.layer.*`` agrupa las capas repetidas."""
    name: str
    repeats: int
    parameters: int
    bytes: int
    tensors: tuple = field(repr=False, default=())


@dataclass(frozen=True)
class Anatomy:
    tensors: tuple
    metadata: dict

    @property
    def parameters(self):
        return sum(t.parameters for t in self.tensors)

    @property
    def bytes(self):
        return sum(t.bytes for t in self.tensors)

    @property
    def dtypes(self):
        out = {}
        for t in self.tensors:
            out[t.dtype] = out.get(t.dtype, 0) + t.parameters
        return out

    def blocks(self):
        """Los tensores por bloque, en el orden del fichero y con las capas juntas."""
        groups = {}
        for t in self.tensors:
            found = re.match(r"(.*?)\.(\d+)\.", t.name)
            key = found.group(1) + ".*" if found else t.name.rsplit(".", 1)[0]
            groups.setdefault(key, []).append((found and found.group(2), t))
        return [Block(k, len({n for n, _ in v}), sum(t.parameters for _, t in v),
                      sum(t.bytes for _, t in v), tuple(t for _, t in v))
                for k, v in groups.items()]


def header_size(first):
    """Bytes de la cabecera, según los 8 primeros del fichero."""
    if len(first) < 8:
        raise WeightsError("The weights file is damaged.")
    size = struct.unpack("<Q", first[:8])[0]
    if not 2 <= size <= MAX_HEADER:
        raise WeightsError("The weights file is damaged.")
    return size


def parse(header, data_bytes=None):
    """``Anatomy`` de una cabecera, con todo comprobado: puede venir de cualquiera."""
    try:
        spec = json.loads(header.decode("utf-8"))
        metadata = spec.pop("__metadata__", {})
        rows = []
        for name, t in spec.items():
            shape, (start, end) = tuple(t["shape"]), t["data_offsets"]
            if not all(type(d) is int and d >= 0 for d in (*shape, start, end)):
                raise ValueError(name)
            tensor = Tensor(name, t["dtype"], shape, end - start)
            if tensor.parameters * BITS[t["dtype"]] != 8 * tensor.bytes:
                raise ValueError(name)
            rows.append((start, end, tensor))
        rows.sort(key=lambda r: r[:2])
        place = 0
        for start, end, _ in rows:            # sin huecos ni solapes, como exige el formato
            if start != place:
                raise ValueError("offsets")
            place = end
        if data_bytes is not None and place != data_bytes:
            raise ValueError("size")
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
        raise WeightsError("The weights file is damaged.") from e
    return Anatomy(tuple(t for *_, t in rows), dict(metadata))


def read(path):
    """``Anatomy`` de un fichero del disco."""
    with open(path, "rb") as f:
        size = header_size(f.read(8))
        header = f.read(size)
        return parse(header, f.seek(0, 2) - 8 - size)


# -- matrices de numpy ---------------------------------------------------------------------------

_NUMPY = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4", "I16": "<i2",
          "I8": "|i1", "U8": "|u1", "BOOL": "|b1"}


def write(file, arrays, metadata=None):
    """Escribe ``{nombre: matriz}`` en un fichero abierto. Devuelve los bytes escritos."""
    import numpy as np
    names = {v: k for k, v in _NUMPY.items()}
    spec, blocks, place = {"__metadata__": metadata or {}}, [], 0
    for name, a in arrays.items():
        a = np.asarray(a)
        flat = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
        spec[name] = {"dtype": names[flat.dtype.str], "shape": list(a.shape),
                      "data_offsets": [place, place + flat.nbytes]}
        place += flat.nbytes
        blocks.append(flat)
    header = json.dumps(spec, ensure_ascii=False).encode("utf-8")
    header += b" " * (-len(header) % 8)
    file.write(struct.pack("<Q", len(header)) + header)
    for b in blocks:
        if b.size:
            file.write(memoryview(b.reshape(-1)).cast("B"))
    return 8 + len(header) + place


def load(path):
    """``({nombre: matriz}, metadatos)`` de un fichero, comprobado antes de leer los datos."""
    import numpy as np
    found = read(path)
    if any(t.dtype not in _NUMPY for t in found.tensors):
        raise WeightsError("The weights file is damaged.")
    out = {}
    with open(path, "rb") as f:
        f.seek(8 + header_size(f.read(8)))
        for t in found.tensors:                      # van en el orden en que están los datos
            a = np.empty(t.shape, dtype=_NUMPY[t.dtype])
            if a.size and f.readinto(memoryview(a.reshape(-1)).cast("B")) != t.bytes:
                raise WeightsError("The weights file is damaged.")
            out[t.name] = a
    return out, found.metadata
