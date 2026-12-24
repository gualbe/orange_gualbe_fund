# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Los mismos cálculos que ``verificar_motor.py``, llamando a cada biblioteca como dice su
documentación y sin nada del add-on. Lo lanza ``verificar_motor.py`` en un proceso aparte.

    python -I -S _directo.py <datos.npz> <salida.npz> <dispositivo> <site>... -- nombre=carpeta...
"""
import json
import sys

corte = sys.argv.index("--")
sys.path.extend(sys.argv[4:corte])
MODELOS = dict(a.split("=", 1) for a in sys.argv[corte + 1:])
DISP = sys.argv[3]

import numpy as np                       # noqa: E402
import torch                             # noqa: E402
from PIL import Image                    # noqa: E402

D = np.load(sys.argv[1])
SERIES = [D["serie0"], D["serie1"]]
FOTOS = [Image.fromarray(a) for a in D["fotos"]]
ETIQUETAS = [str(v) for v in D["etiquetas"]]


def tabicl(ruta):
    from tabicl import TabICLClassifier, TabICLRegressor
    kw = dict(device=DISP, allow_auto_download=False)
    c = TabICLClassifier(model_path=ruta + "/clasificador.ckpt", **kw).fit(D["X"], D["yc"])
    r = TabICLRegressor(model_path=ruta + "/regresor.ckpt", **kw).fit(D["X"], D["yr"])
    q = r.predict(D["N"], output_type=["mean", "quantiles"], alphas=[.1, .5, .9])
    return {"proba": c.predict_proba(D["N"]), "media": q["mean"], "cuantiles": q["quantiles"]}


def chronos(ruta):
    from chronos import BaseChronosPipeline
    p = BaseChronosPipeline.from_pretrained(ruta, device_map=DISP)
    # el add-on pronostica cada serie por separado; la biblioteca de Chronos-3, por defecto, no
    kw = dict(prediction_length=24, quantile_levels=[.1, .5, .9], cross_learning=False)
    q, m = p.predict_quantiles(SERIES, **kw)
    cov = [{"target": SERIES[0], "past_covariates": {"t": D["cov"][:len(SERIES[0])]},
            "future_covariates": {"t": D["cov"][-24:]}}]
    qc, _ = p.predict_quantiles(cov, **kw)
    return {"cuantiles": np.concatenate([np.asarray(v) for v in q]),
            "punto": np.concatenate([np.asarray(v) for v in m]), "covariable": np.asarray(qc[0])}


def dinov2(ruta):
    from transformers import AutoImageProcessor, AutoModel
    m, p = AutoModel.from_pretrained(ruta).to(DISP).eval(), AutoImageProcessor.from_pretrained(ruta)
    with torch.no_grad():
        out = m(**p(images=FOTOS, return_tensors="pt").to(DISP))
    return {"rasgos": out.pooler_output.cpu().numpy()}


def siglip(ruta):
    from transformers import pipeline
    p = pipeline("zero-shot-image-classification", model=ruta, device=DISP)
    out = [{r["label"]: r["score"] for r in p(f, candidate_labels=ETIQUETAS)} for f in FOTOS]
    return {"encaje": np.array([[o[e] for e in ETIQUETAS] for o in out])}


def timm(ruta):
    import timm as t
    m = t.create_model("local-dir:" + ruta, pretrained=True).to(DISP).eval()
    f = t.data.create_transform(**t.data.resolve_model_data_config(m), is_training=False)
    x = torch.stack([f(i) for i in FOTOS]).to(DISP)
    with torch.no_grad():
        out = {"rasgos": m.forward_head(m.forward_features(x), pre_logits=True).cpu().numpy()}
        if m.num_classes:
            out["proba"] = m(x).softmax(1).cpu().numpy()
    return out


def timesfm3(ruta):
    from timesfm3 import TimesFM3Forecaster
    m = TimesFM3Forecaster.from_pretrained(ruta, device=DISP, local_files_only=True)
    # de una en una: juntas, la corta se rellena hasta la larga y su pronóstico cambia. El motor
    # las agrupa por largura para que no pase
    out = [o for s in SERIES for o in m.predict_batch([s], horizon=24, return_quantiles=True)]
    return {"punto": np.stack([np.asarray(o.forecast).ravel() for o in out]),
            "cuantiles": np.stack([np.asarray(o.quantiles).reshape(24, -1) for o in out])}


def tabfm(ruta):
    import pandas as pd
    from tabfm import TabFMClassifier, TabFMRegressor
    from tabfm.src.pytorch import tabfm_v1_0_0 as v
    x, n = (pd.DataFrame(D[k], columns=["c%d" % i for i in range(D[k].shape[1])])
            for k in ("X", "N"))
    red = lambda t: v.TabFM_HF.from_pretrained(ruta, subfolder=t).to(torch.bfloat16).to(DISP).eval()
    c, r = TabFMClassifier(model=red("classification")), TabFMRegressor(model=red("regression"))
    yr = D["yr"].astype("float32") if DISP == "mps" else D["yr"]     # en la GPU de Apple falla
    return {"proba": c.fit(x, D["yc"]).predict_proba(n), "media": r.fit(x, yr).predict(n)}


salida = {}
for nombre, ruta in MODELOS.items():
    for k, v in globals()[nombre.split(":")[0]](ruta).items():
        salida[nombre + "/" + k] = np.asarray(v, dtype=float)
np.savez(sys.argv[2], **salida)
print(json.dumps(sorted(salida)))
