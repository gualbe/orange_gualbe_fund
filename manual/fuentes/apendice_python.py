# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""El programa del apéndice A del manual, que lo copia de aquí. Lo ejecuta ejercicios.py (parte p)."""
# --
from Orange.data import Table
from Orange.evaluation import CrossValidation, RMSE
from orangecontrib.orange_gualbe_fund import api, evaluate, runtime
from orangecontrib.orange_gualbe_fund.learner import FoundationLearner

models = runtime.models()                       # el almacén de este ordenador
for entry in models.catalog:
    print(entry.name, entry.data, entry.licence.name, round(entry.size / 1e6), "MB")

# El motor y el modelo, si faltan (usa la red)
ref = api.default(models, api.TABLE)            # TabICLv2
api.prepare(models, api.pending(models, ref))

# Como cualquier otro algoritmo de Orange
data = Table("housing")
print(RMSE(CrossValidation(k=5)(data, [FoundationLearner(ref)])))

# Medirlo junto a sus referencias, con las mismas particiones para todos
plan = evaluate.Plan.make(api.TABLE, data, evaluate.Setup(folds=5, repeats=2))
run = evaluate.Evaluation(plan, [ref])
run.run()
outcome = run.outcome("rmse")
for row in outcome.rows:
    print(row.who.name, row.metrics["rmse"])

models.close()                                  # cierra el proceso motor
