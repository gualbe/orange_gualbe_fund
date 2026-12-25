# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Si unos datos ya los vio un modelo al entrenarlo.

Evaluar una versión ajustada con las filas de las que aprendió la hace parecer mejor de lo que es.
Para notarlo, de cada fila se guarda una huella, que se reconoce aunque la tabla sea un trozo, esté
en otro orden, tenga más columnas o les hayan cambiado el nombre.

Se guardan dos cosas, y ninguna permite recuperar los datos:

* en ``seen/``, que nunca sale del equipo, las huellas de cada fila, hechas con una clave secreta
  de este ordenador;
* en el manifiesto, que sí viaja al exportar, dos mapas de bits. Cada fila enciende un bit en cada
  uno y la mitad acaban encendidos: a una fila de cada cuatro que el modelo no ha visto le toca
  también encendido en los dos, así que de una suelta no se puede afirmar nada; de decenas, si todas
  dan encendido, no es casualidad.

Qué es una fila depende de los datos: sus columnas, el contenido de una imagen o, en una serie,
ocho valores seguidos cuyo siguiente valor también estaba en el entrenamiento.
"""
import base64
import hashlib
import json
import math
import os
from dataclasses import dataclass

import numpy as np

from . import files as fs
from . import safetensors

FORMAT = 1
WINDOW = 8                    # pasos de una serie que la identifican
GROUPS, LEAST = 6, 4          # grupos de columnas, por si luego falta alguna; y su tamaño mínimo
MOST = 12                     # mapas de bits, como mucho: el propio y los de sus antecesoras
NO, YES, UNKNOWN = "no", "yes", "unknown"
_MASK = np.uint64(0xFFFFFFFFFFFFFFFF)


@dataclass(frozen=True)
class Seen:
    """Cuántas filas de unos datos vio el modelo al entrenarlo."""
    verdict: str = NO             # ``unknown``: no se puede saber
    rows: int = 0                 # cuántas, más o menos
    total: int = 0

    def to_dict(self):
        return {"verdict": self.verdict, "rows": self.rows, "total": self.total}


# -- huellas -------------------------------------------------------------------------------------

def _number(key, *what):
    text = "\0".join(str(w) for w in what).encode("utf-8", "surrogatepass")
    return int.from_bytes(hashlib.blake2b(text, key=key[:64], digest_size=8).digest(), "little")


def _mix(x):
    """splitmix64: que un bit distinto cambie todos los demás."""
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def rounded(x):
    """Con seis cifras: pasar por un fichero o por 32 bits no debe cambiar la huella."""
    x = np.array(x, dtype=np.float64)
    ok = np.isfinite(x) & (x != 0)
    out = np.where(np.isfinite(x), 0., x)
    power = np.floor(np.log10(np.abs(x[ok])))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        unit = 10. ** (5 - power)
        some = np.rint(x[ok] * unit) / unit
    out[ok] = np.where(np.isfinite(some), some, x[ok])
    out[np.isnan(x)] = np.nan
    return out + 0.


def _column(values, key):
    """Un número por valor. Las categorías, por su texto: su orden cambia de un fichero a otro."""
    values = np.asarray(values)
    if values.dtype.kind in "OUS":
        texts, place = np.unique(np.array(["" if v is None else str(v) for v in values],
                                          dtype=object), return_inverse=True)
        return np.array([_number(key, "text", t) for t in texts], dtype=np.uint64)[place] \
            if len(texts) else np.zeros(0, np.uint64)
    return _mix(rounded(values).view(np.uint64) ^ np.uint64(_number(key, "number")))


def _finish(total, key):
    """La huella de verdad, que no se puede deshacer sin la clave."""
    return np.array([int.from_bytes(hashlib.blake2b(v.tobytes(), key=key[:64], digest_size=8)
                                    .digest(), "little") for v in total], dtype=np.uint64)


def _sum(cells):
    with np.errstate(over="ignore"):
        return np.add.reduce(cells, axis=0, dtype=np.uint64)


def table_rows(columns, key):
    """``{"all": huellas, "bag": …, "part0": …}`` de las filas de una tabla.

    ``columns``: ``[(nombre, valores)]``. ``all`` cuenta con los nombres y no con el orden; ``bag``
    solo con los valores, por si se han cambiado los nombres. ``part…`` son solo algunas columnas.
    """
    cells = {str(n): _column(v, key) for n, v in columns}
    named = {n: _mix(c ^ np.uint64(_number(key, "column", n))) for n, c in cells.items()}
    order = sorted(named, key=lambda n: _number(key, "column", n))
    out = {"all": _finish(_sum([named[n] for n in order]), key),
           "bag": _finish(_sum([_mix(c) for c in cells.values()]), key)}
    many = min(GROUPS, len(order) // LEAST)
    for i in range(many if many > 1 else 0):
        out["part%d" % i] = _finish(_sum([named[n] for n in order[i::many]]), key)
    return out, [_number(key, "column", n) for n in order]


def series_rows(series, key, inside=True):
    """Huellas de los tramos de unas series. Con ``inside``, solo los que tienen un valor después:
    son los que dicen que ese valor ya se vio."""
    out = []
    for y in series:
        y = rounded(y)
        n = len(y) - WINDOW + (0 if inside else 1)
        if n > 0:
            out.append(_windows(y, np.arange(n) + WINDOW, key))
    return np.concatenate(out) if out else np.zeros(0, np.uint64)


def _windows(y, ends, key):
    """La huella de los ``WINDOW`` valores que acaban justo antes de cada sitio. ``y``, redondeada."""
    cells = _column(y, key)
    return _finish(_sum([_mix(cells[ends - i - 1] ^ np.uint64(_number(key, "place", i)))
                         for i in range(WINDOW)]), key)


# -- lo que se guarda ----------------------------------------------------------------------------

def secret(root):
    """La clave de este ordenador. Se crea la primera vez y no sale de aquí."""
    path = os.path.join(root, "seen", "key")
    try:
        with open(path, "rb") as f:
            found = f.read(64)
        if len(found) == 32:
            return found
    except OSError:
        pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with fs.FileLock(path + ".lock").held():
        if os.path.exists(path) and os.path.getsize(path) == 32:
            with open(path, "rb") as f:
                return f.read(64)
        fs.write_atomic(path, os.urandom(32))
        os.chmod(path, 0o600)
    return secret(root)


def _bits(prints):
    """Mapa de bits con la mitad encendidos, más o menos."""
    prints = np.unique(prints)
    size = max(64, int(math.ceil(len(prints) / math.log(2) / 8)) * 8)
    on = np.zeros(size, dtype=bool)
    on[(prints % np.uint64(size)).astype(np.int64)] = True
    return base64.b64encode(np.packbits(on).tobytes()).decode()


def _lit(text, prints):
    """``(encendidos, si está cada uno)``: la parte encendida del mapa y las filas que dan ahí."""
    on = np.unpackbits(np.frombuffer(base64.b64decode(text, validate=True), dtype="u1")).astype(bool)
    return float(on.mean()), on[(prints % np.uint64(len(on))).astype(np.int64)]


def _chance(prints, fresh=None):
    """Parte de unas filas que se repiten sin ser la misma."""
    if not len(prints):
        return 0.
    _, place, many = np.unique(prints, return_inverse=True, return_counts=True)
    own = float((many[place] > 1).mean())
    return round(max(own, float(np.isin(fresh, prints).mean()) if fresh is not None and len(fresh)
                     else 0.), 4)


@dataclass
class Record:
    """Con qué aprendió una versión. ``chance``: por cada clase de huella, la parte de las filas que
    son iguales a otra sin ser la misma: en una tabla con pocos valores distintos, muchas."""
    kind: str
    prints: dict                  # nombre -> huellas con la clave de este ordenador
    columns: list
    chance: dict
    public: dict                  # lo que va en el manifiesto

    @classmethod
    def of_table(cls, root, columns, fresh=None):
        """``fresh``: las mismas columnas de unas filas que no se han usado."""
        prints, names = table_rows(columns, secret(root))
        new = table_rows(fresh, secret(root))[0] if fresh is not None and len(fresh[0][1]) else {}
        chance = {k: _chance(v, new.get(k)) for k, v in prints.items()}
        salt = os.urandom(16)
        open_, _ = table_rows(columns, salt)
        return cls("table", prints, names, chance, {
            "format": FORMAT, "kind": "table", "salt": salt.hex(), "chance": chance["all"],
            "bag_chance": chance["bag"],
            # ocho bits de cada nombre: sirven para elegir columnas y no para saber cómo se llaman
            "columns": sorted(_number(salt, "column", n) % 256 for n, _ in columns),
            "bits": _bits(open_["all"]), "bag": _bits(open_["bag"])})

    @classmethod
    def of_images(cls, root, digests):
        key, salt = secret(root), os.urandom(16)
        make = lambda k: np.array([_number(k, "image", d) for d in digests], dtype=np.uint64)
        return cls("image", {"all": make(key)}, [], {}, {
            "format": FORMAT, "kind": "image", "salt": salt.hex(), "chance": 0.,
            "bits": _bits(make(salt))})

    @classmethod
    def of_series(cls, root, series, fresh=()):
        """``fresh``: ``(serie entera, desde dónde no se ha usado)``."""
        key, salt = secret(root), os.urandom(16)
        mine = series_rows(series, key)
        new = [_windows(rounded(y), np.arange(a + WINDOW, len(y) + 1), key) for y, a in fresh
               if len(y) - a >= WINDOW]
        chance = _chance(mine, np.concatenate(new) if new else None)
        return cls("series", {"all": mine}, [], {"all": chance}, {
            "format": FORMAT, "kind": "series", "salt": salt.hex(), "chance": chance,
            "bits": _bits(series_rows(series, salt))})

    def save(self, root, version):
        """Las huellas, en la parte que no sale del equipo."""
        path = _path(root, version)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        arrays = {k: np.unique(v) for k, v in self.prints.items()}
        arrays["columns"] = np.array(self.columns, dtype=np.uint64)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            safetensors.write(f, {k: v.view(np.int64) for k, v in arrays.items()},
                              {"kind": self.kind, "chance": json.dumps(self.chance)})
        os.replace(tmp, path)


def _path(root, version):
    return os.path.join(root, "seen", version + ".safetensors")


def forget(root, version):
    try:
        os.remove(_path(root, version))
    except OSError:
        pass


# -- comparar ------------------------------------------------------------------------------------

def _judge(hits, total, chance):
    """El veredicto, sin tomar por aprendidas unas pocas filas que se repiten solas."""
    if not total or not hits:
        return Seen(NO, 0, total)
    expected = total * chance + 4 * math.sqrt(total * chance * (1 - chance) + 1e-12)
    if hits <= max(expected, .02 * total if total >= 50 else 0):
        # si es normal que se repitan muchas, que coincidan no dice ni que sí ni que no
        return Seen(UNKNOWN if chance > .1 else NO, hits, total)
    return Seen(YES, hits, total)


def _known(root, version):
    try:
        arrays, meta = safetensors.load(_path(root, version))
        chance = json.loads(meta["chance"])
        return {k: v.view(np.uint64) for k, v in arrays.items()}, {
            k: float(v) for k, v in chance.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, safetensors.WeightsError):
        return None


class Rows:
    """Unos datos con los que se quiere evaluar o predecir."""

    def __init__(self, kind, value):
        self.kind, self.value = kind, value      # columnas, huellas de ficheros, o series y cortes
        self.total = len(value[0][1]) if kind == "table" and value else (
            len(value) if kind == "image" else sum(len(e) for _, e in value))

    def _prints(self, key, columns=None):
        if self.kind == "table":
            some = self.value if columns is None else [c for c in self.value if c[0] in columns]
            return table_rows(some, key)[0]
        if self.kind == "image":
            return {"all": np.array([_number(key, "image", d) for d in self.value], np.uint64)}
        out = []
        for y, ends in self.value:
            ends = np.asarray(ends, dtype=np.int64)
            out.append(_windows(rounded(y), ends[ends >= WINDOW], key))
        return {"all": np.concatenate(out) if out else np.zeros(0, np.uint64)}

    def against_own(self, root, record, chance):
        """Con las huellas guardadas aquí."""
        key = secret(root)
        if self.kind != "table":
            mine = self._prints(key)["all"]
            return _judge(int(np.isin(mine, record["all"]).sum()), len(mine), chance.get("all", 0.))
        wanted = set(record["columns"].tolist())
        there = [n for n, _ in self.value if _number(key, "column", n) in wanted]
        if len(there) == len(wanted):
            return _judge(int(np.isin(self._prints(key, there)["all"], record["all"]).sum()),
                          self.total, chance.get("all", 0.))
        best = Seen(NO, 0, self.total)
        if len(self.value) == len(wanted):                    # por si solo cambian los nombres
            best = _judge(int(np.isin(self._prints(key)["bag"], record["bag"]).sum()), self.total,
                          chance.get("bag", 0.))
        return self._parts(key, record, chance, there, best) if best.verdict == NO else best

    def _parts(self, key, record, chance, there, best):
        """Faltan columnas: se mira con los grupos que están enteros."""
        named = {_number(key, "column", n): n for n in there}
        order = sorted(record["columns"].tolist())
        many = sum(k.startswith("part") for k in record)
        columns, checked = dict(self.value), False
        for i in range(many):
            group = order[i::many]
            if all(c in named for c in group):
                some = [(named[c], columns[named[c]]) for c in group]
                found = _judge(int(np.isin(table_rows(some, key)[0]["all"],
                                           record["part%d" % i]).sum()), self.total,
                               chance.get("part%d" % i, 0.))
                checked = checked or found.verdict != UNKNOWN
                if found.verdict == YES and found.rows > best.rows:
                    best = found
        # con unas pocas columnas en común no se puede saber
        return best if checked or not there else Seen(UNKNOWN, 0, self.total)

    def against_public(self, public):
        """Con el mapa de bits de un manifiesto: solo se sabe del conjunto."""
        try:
            salt, chance = bytes.fromhex(public["salt"]), float(public.get("chance") or 0)
            chance = min(max(chance, 0.), 1.)
            if self.kind != "table":
                lit = [_lit(public["bits"], self._prints(salt)["all"])]
            else:
                wanted, lit = list(public["columns"]), []
                there = [n for n, _ in self.value if _number(salt, "column", n) % 256 in wanted]
                if len(there) >= len(wanted):
                    for extra in _choices(there, wanted, salt):
                        mine = self._prints(salt, extra)
                        (one, a), (two, b) = (_lit(public[m], mine[k]) for m, k in (
                            ("bits", "all"), ("bag", "bag")))
                        lit.append((one * two, a & b))     # con los dos mapas se nota antes
                elif len(self.value) == len(wanted):
                    lit.append(_lit(public["bag"], self._prints(salt)["bag"]))
                    chance = min(max(float(public.get("bag_chance") or 0), 0.), 1.)
                if not lit:
                    return Seen(UNKNOWN if there else NO, 0, self.total)
        except (KeyError, TypeError, ValueError, AttributeError):
            return Seen(UNKNOWN, 0, self.total)       # un manifiesto que no se entiende
        best = Seen(NO, 0, self.total)
        for share, on in lit:
            n = len(on)
            if not n or share >= 1:
                continue
            real = max(0., (on.mean() - share) / (1 - share))
            noise = 4 * math.sqrt(share * (1 - share) / n) / (1 - share)
            if real > noise:
                found = _judge(int(round(real * n)), n, chance)
                best = max(best, found, key=lambda s: s.rows)
            elif real > .8 * noise or n < 20 and on.all():    # muy pocas filas para saberlo
                best = Seen(UNKNOWN, 0, n) if best.verdict == NO else best
        return best


def _choices(there, wanted, salt, most=16):
    """Maneras de elegir las columnas cuando a alguna le sale el mismo número que a otra."""
    from itertools import combinations, islice, product
    of = {}
    for n in there:
        of.setdefault(_number(salt, "column", n) % 256, []).append(n)
    sets = [list(combinations(of.get(k, ()), wanted.count(k))) for k in sorted(set(wanted))]
    for pick in islice(product(*sets), most):
        yield {n for group in pick for n in group}


def check(store, version, rows):
    """``Seen``: lo que vieron de ``rows`` una versión, la que ajusta y las anteriores a ella."""
    best, todo, done = Seen(NO, 0, rows.total), [version], set()
    order = {NO: 0, UNKNOWN: 1, YES: 2}

    def better(found):
        nonlocal best
        if (order[found.verdict], found.rows) > (order[best.verdict], best.rows):
            best = found
    while todo:
        v = todo.pop()
        if v is None or v in done:
            continue
        done.add(v)
        try:
            m = store.get(v)
        except Exception:  # pylint: disable=broad-except
            continue                                   # ya no está: responden sus mapas de bits
        todo += [m["parent"], m["base"]]
        public = _public(m)
        mine = _known(store.root, v)
        if mine is not None and any(p.get("kind") == rows.kind for p in public[:1]):
            better(rows.against_own(store.root, *mine))
            public = public[1:]
        for p in public:
            if p.get("kind") == rows.kind:
                better(rows.against_public(p))
    return best


def _public(manifest):
    """Los mapas de bits de una versión: el suyo y los de sus antecesoras."""
    training = manifest.get("training")
    found = training.get("seen") if isinstance(training, dict) else None
    return [p for p in found[:MOST] if isinstance(p, dict)] if isinstance(found, list) else []


def trained(manifest):
    """Si una versión aprendió de unos datos del usuario, y por tanto hay que mirarlo."""
    return bool(_public(manifest))


def inherited(store, *versions):
    """Los mapas de bits que hereda una versión nueva."""
    out = []
    for v in versions:
        if v is not None:
            for p in _public(store.get(v)):
                if p not in out:
                    out.append(p)
    return out
