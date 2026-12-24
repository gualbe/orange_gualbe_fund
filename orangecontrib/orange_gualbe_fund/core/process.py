# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Lanzar procesos sin ``fork`` (trampa 45 del hub; viene de orange_gualbe_green).

Con ``close_fds=False`` y sin ``cwd``, Python usa ``posix_spawn``. Con ``fork``, si otro hilo
está dentro de BLAS, el proceso se bloquea para siempre en macOS. Los descriptores de Python
no se heredan, así que no se escapa ninguno.
"""
import os
import subprocess
import sys

_HIDDEN = {"creationflags": 0x08000000} if os.name == "nt" else {}      # sin consola


def spawn(args, **kwargs):
    if "cwd" in kwargs or not os.path.dirname(args[0]):
        raise ValueError("spawn needs a full path and no cwd")
    return subprocess.Popen(args, close_fds=False, **_HIDDEN, **kwargs)


def python_executable():
    """El Python de esta instalación de Orange, sin ventana ni icono.

    Dentro de la app, ``sys.executable`` puede ser su lanzador gráfico (``PythonApp``,
    ``pythonw.exe``); el de línea de órdenes está al lado.
    """
    folder, name = os.path.split(sys.executable)
    wanted = "python.exe" if os.name == "nt" else "python"
    if name.lower() in ("pythonapp", "pythonw.exe") \
            and os.path.exists(os.path.join(folder, wanted)):
        return os.path.join(folder, wanted)
    return sys.executable
