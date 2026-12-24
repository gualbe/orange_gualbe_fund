# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Mensajes entre Orange y el proceso motor. Lo usan los dos lados.

Cada mensaje es: ``FUND``, el tamaño de la cabecera (4 bytes), la cabecera en JSON y las
matrices en crudo, en el orden en que las lista la cabecera. Sin pickle: leer un mensaje no
puede ejecutar nada, y da igual que cada lado tenga otra versión de numpy.
"""
import json
import struct

import numpy as np

VERSION = 1
MAGIC = b"FUND"
MAX_HEADER = 64 << 20
DTYPES = ("<f2", "<f4", "<f8", "|i1", "|u1", "|b1", "<i2", "<i4", "<i8")
_HEAD = struct.Struct("<4sI")


class ProtocolError(Exception):
    """Lo que ha llegado no es un mensaje."""


def _plain(value):
    """Tipos de numpy a los de JSON."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (tuple, set, frozenset)):
        return list(value)
    raise TypeError("%s cannot be sent" % type(value).__name__)


def write(stream, message, arrays=None):
    table, blocks = [], []
    for name, a in (arrays or {}).items():
        a = np.asarray(a)
        a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<")).reshape(a.shape)
        if a.dtype.str not in DTYPES:
            raise TypeError("%s cannot be sent" % a.dtype)
        table.append([name, a.dtype.str, list(a.shape)])
        blocks.append(a)
    # JSON no tiene NaN ni infinito: que falle aquí y no al leerlo en el otro lado
    header = json.dumps(dict(message, arrays=table), default=_plain,
                        allow_nan=False).encode("utf-8")
    if len(header) > MAX_HEADER:
        raise ValueError("message too long")
    stream.write(_HEAD.pack(MAGIC, len(header)) + header)
    for a in blocks:
        if a.size:
            stream.write(memoryview(a).cast("B"))
    stream.flush()


def _exactly(stream, n):
    data = bytearray(n)
    view, place = memoryview(data), 0
    while place < n:
        got = stream.readinto(view[place:])
        if not got:
            raise EOFError
        place += got
    return data


def read(stream):
    """``(mensaje, matrices)``. ``EOFError`` si el otro lado se ha ido."""
    magic, size = _HEAD.unpack(bytes(_exactly(stream, _HEAD.size)))
    if magic != MAGIC or size > MAX_HEADER:
        raise ProtocolError("bad header")
    try:
        message = json.loads(_exactly(stream, size).decode("utf-8"))
        table = message.pop("arrays")
    except (ValueError, KeyError, AttributeError) as e:
        raise ProtocolError("bad header") from e
    arrays = {}
    for name, dtype, shape in table:
        if dtype not in DTYPES or any(type(d) is not int or d < 0 for d in shape):
            raise ProtocolError("bad array")
        count = 1
        for d in shape:
            count *= d
        data = _exactly(stream, count * int(np.dtype(dtype).itemsize))
        arrays[name] = np.frombuffer(data, dtype=dtype).reshape(shape)
    return message, arrays
