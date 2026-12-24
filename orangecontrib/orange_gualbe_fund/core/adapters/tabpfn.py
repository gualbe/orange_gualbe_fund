# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""TabPFN, de Prior Labs. Preparado, pero todavía sin activar.

Sus autores piden iniciar sesión y aceptar la licencia en su web, una vez. Eso lo hace su propia
biblioteca (``tabpfn.browser_auth.ensure_license_accepted``), que abre el navegador y guarda la
credencial donde ella decide. El add-on no la lee, no la guarda y no baja los pesos por otro
camino: ``sources.download`` se niega con ``LoginRequired``. La interfaz de ese paso llega con el
Explorer (fase 2), y hasta entonces cargar un modelo de esta familia da un error claro.
"""
from .base import ModelError
from .table import TableAdapter


class TabPFN(TableAdapter):
    extra = "tabpfn"              # añadido del motor que necesita (``Engine.install``)

    def load(self, folder, delta, options, part, device, ctx):
        raise ModelError("TabPFN is not available yet: it needs to sign in with its authors.")
