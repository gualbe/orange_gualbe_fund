# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Utilidades comunes de los tests (scripts sin pytest)."""
import atexit
import json
import os
import shutil
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def carpeta():
    """Carpeta temporal que se borra al terminar el test."""
    path = tempfile.mkdtemp(prefix="ogfund-test-")
    atexit.register(shutil.rmtree, path, True)
    return path


def _aislar():
    """Ajustes de los widgets e idioma en carpetas temporales (trampa 38 del hub)."""
    try:
        from orangewidget.settings import set_widget_settings_dir_components
        set_widget_settings_dir_components(carpeta(), "tests")
    except ImportError:
        pass
    base = carpeta()
    os.environ["XDG_CONFIG_HOME"] = base
    os.makedirs(os.path.join(base, "orange_gualbe_fund"))
    with open(os.path.join(base, "orange_gualbe_fund", "settings.json"), "w",
              encoding="utf-8") as f:
        json.dump({"language": "en"}, f)
    from orangecontrib.orange_gualbe_fund import i18n
    i18n.write_help_pref = lambda lang: None
    # el almacén del usuario no se toca ni se lee
    from orangecontrib.orange_gualbe_fund.core import files
    raiz = carpeta()
    files.carpeta_real, files.default_root = files.default_root, lambda: raiz


_aislar()
_state = {"fallos": 0, "ok": 0}


def check(ok, msg):
    print(("OK   " if ok else "FAIL ") + msg)
    _state["ok" if ok else "fallos"] += 1


def lanza(error, hacer, msg, texto=None):
    """Comprueba que ``hacer()`` lanza ``error`` (y que su mensaje contiene ``texto``)."""
    try:
        hacer()
    except error as e:
        check(texto is None or texto in str(e), msg + " [%s]" % str(e)[:90])
    except Exception as e:  # pylint: disable=broad-except
        check(False, "%s: lanzó %s: %s" % (msg, type(e).__name__, e))
    else:
        check(False, msg + ": no lanzó nada")


def fin():
    print("%d comprobaciones, %d fallos" % (_state["ok"] + _state["fallos"], _state["fallos"]))
    sys.exit(1 if _state["fallos"] else 0)
