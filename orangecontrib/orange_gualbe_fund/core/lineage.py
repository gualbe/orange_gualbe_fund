# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""El parentesco de las versiones guardadas, y en qué se diferencian dos."""
from dataclasses import dataclass, field


@dataclass
class Node:
    manifest: dict
    children: list = field(default_factory=list)
    lost: bool = False                    # salía de otra que ya no está


def tree(manifests):
    """Los ``Node`` de los que no salen de ninguna otra, con sus descendientes.

    Una versión cuelga de aquella de la que sale (``parent``) o, si no la tiene o ya no está, del
    modelo que ajusta (``base``).
    """
    nodes = {m["id"]: Node(m) for m in manifests}
    above = {}
    for m in manifests:
        wanted = [v for v in (m["parent"], m["base"]) if v and v != m["id"]]
        above[m["id"]] = next((v for v in wanted if v in nodes), None)
        nodes[m["id"]].lost = bool(m["parent"]) and m["parent"] not in nodes
    roots = []
    for key, node in nodes.items():
        up, seen = above[key], {key}
        while up is not None and up not in seen:       # un manifiesto estropeado podría dar vueltas
            seen.add(up)
            up = above[up]
        if above[key] is None or up is not None:
            above[key] = None
            roots.append(node)
        else:
            nodes[above[key]].children.append(node)
    for node in nodes.values():
        node.children.sort(key=_order)
    return sorted(roots, key=_order)


def _order(node):
    m = node.manifest
    return m["name"].lower(), m["number"]


def dependants(manifests, version):
    """``(necesitan sus pesos, salen de ella)``: lo que cambia si se borra una versión."""
    needs = [m for m in manifests if m["base"] == version]
    return needs, [m for m in manifests if m["parent"] == version and m["base"] != version]


# En qué se comparan dos versiones: (grupo, nombre en inglés, cómo se saca)
_FIELDS = (
    ("Where it comes from", "Kind", lambda m: m["kind"]),
    ("Where it comes from", "Repository", lambda m: _of(m["origin"], "repo")),
    ("Where it comes from", "Exact commit", lambda m: _of(m["origin"], "commit")),
    ("Where it comes from", "Base model", lambda m: m["base"]),
    ("Where it comes from", "Comes from", lambda m: m["parent"]),
    ("Terms of use", "Licence", lambda m: m["licence"].get("name") or m["licence"]["id"]),
    ("Terms of use", "Restricted", lambda m: m["licence"]["restricted"]),
    ("Terms of use", "Forbids", lambda m: ", ".join(sorted(map(str, m["forbids"]))) or None),
    ("What it does", "Tasks", lambda m: tuple(m["tasks"])),
    ("What it does", "Family", lambda m: m["adapter"]),
    ("What it does", "Size", lambda m: sum(f["size"] for f in m["files"].values())),
    ("How it was made", "Seed", lambda m: m["seed"]),
)
_NESTED = (("What it does", "options"), ("How it was made", "recipe"),
           ("Data it learnt from", "data"), ("Libraries", "libraries"))


def _of(d, key):
    return d.get(key) if isinstance(d, dict) else None


@dataclass(frozen=True)
class Row:
    group: str
    name: str                             # en inglés, si ``fixed``; si no, tal como está guardado
    left: object
    right: object
    fixed: bool = True

    @property
    def same(self):
        return self.left == self.right


def _flat(value, prefix=""):
    """Diccionarios dentro de otros, en una lista: ``{"optimizer.lr": 0.001}``."""
    if not isinstance(value, dict):
        return {prefix: value} if prefix and value not in (None, [], "") else {}
    out = {}
    for k, v in value.items():
        out.update(_flat(v, "%s.%s" % (prefix, k) if prefix else str(k)))
    return out


def compare(a, b):
    """``Row`` de todo lo que se sabe de alguna de las dos: iguales y distintas."""
    out = [Row(g, n, get(a), get(b)) for g, n, get in _FIELDS]
    for group, key in _NESTED:
        left, right = _flat(a[key]), _flat(b[key])
        out += [Row(group, n, left.get(n), right.get(n), False)
                for n in sorted(set(left) | set(right))]
    order = list(dict.fromkeys(r.group for r in out))
    return sorted((r for r in out if r.left is not None or r.right is not None),
                  key=lambda r: order.index(r.group))
