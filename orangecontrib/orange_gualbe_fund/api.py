# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Parte pública del núcleo: lo que usan los widgets y otros add-ons.

No importa Qt ni PyTorch. Lo que no está aquí puede cambiar sin avisar.
"""
from .core.areas import AREAS, DATA, FAMILY, GENERAL, REVIEWED, TAGS  # noqa: F401
from .core.cancel import Cancelled  # noqa: F401
from .core.catalog import (CLASSIFICATION, DIRECT, EMBEDDING, FORECAST, GATED,  # noqa: F401
                           IMAGE, LOGIN, REGRESSION, SERIES, TABLE, ZERO_SHOT, Catalog, Entry, Licence)
from .core.client import Answer, Client, WorkerDied, WorkerError  # noqa: F401
from .core.adapters.base import ModelError  # noqa: F401
from .core.design import KINDS, LAST, LORA, MODES, SCRATCH, SIZES, Design  # noqa: F401
from .core.engine import (DAMAGED, MISSING, OUTDATED, READY, UNSUPPORTED,  # noqa: F401
                          Engine, EngineError, Plan)
from .core.evaluations import Report  # noqa: F401
from .core.files import BusyError, fingerprint  # noqa: F401
from .core.http import Http, SourceError, TooMany, Unreachable  # noqa: F401
from .core.models import Models, Series  # noqa: F401
from .core.reference import ModelRef, available, default  # noqa: F401
from .core.setup import Pending, fits_here, pending, prepare  # noqa: F401
from .core.sources import PIPELINES, LoginRequired, anatomy, missing, search  # noqa: F401
from .core.store import (ACTIVE, ARCHIVED, BASE, DRAFT, OWN, STATES, VALIDATED,  # noqa: F401
                         LicenceError, Store, StoreError, new_manifest)
from .core.trainer import Order, Trained, cannot_tune, train  # noqa: F401
from .core.training import Trainings  # noqa: F401
from .core.transfer import EXTENSION  # noqa: F401
from .i18n import LocalizedError, LocalizedMessage, msg_text  # noqa: F401

VERSION = 1                   # sube si algo de esto deja de ser compatible
