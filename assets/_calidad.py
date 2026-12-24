# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Si los modelos aciertan, y no solo si dan lo mismo que su biblioteca. Lo usa
``verificar_motor.py``. Todos los datos están ya en el equipo: los de scikit-learn, los de
statsmodels y, en Mac, los dibujos de usuario del sistema.
"""
import glob
import os
import re
import subprocess
import warnings

import numpy as np

from orangecontrib.orange_gualbe_fund import api


def _fila(nombre, valores, ancho=30):
    print("     %-*s %s" % (ancho, nombre, "  ".join("%-9s" % v for v in valores)), flush=True)


# -- tablas: validación cruzada de 3 partes ----------------------------------------------------

def tablas(m, versiones):
    """``{tarea: {modelo: error medio}}``: pérdida logarítmica y RMSE relativo a la media."""
    from sklearn import datasets as sk
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.metrics import accuracy_score, log_loss
    from sklearn.model_selection import KFold, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(3)
    x = rng.normal(size=(400, 6))
    cruce = x[:, 0] * x[:, 1] + np.sin(2 * x[:, 2]) + .2 * rng.normal(size=400)
    digitos = sk.load_digits(return_X_y=True)
    pocos = rng.permutation(len(digitos[1]))[:600]
    casos = [("classification", "cáncer de mama", *sk.load_breast_cancer(return_X_y=True)),
             ("classification", "vinos", *sk.load_wine(return_X_y=True)),
             ("classification", "dígitos (600)", digitos[0][pocos], digitos[1][pocos]),
             ("classification", "interacción inventada", x, (cruce > 0).astype(int)),
             ("regression", "diabetes", *sk.load_diabetes(return_X_y=True)),
             ("regression", "interacción inventada", x, cruce)]
    total = {}
    for tarea, nombre, x, y in casos:
        clases = int(y.max()) + 1 if tarea == "classification" else None
        partes = (StratifiedKFold if clases else KFold)(3, shuffle=True, random_state=0)
        previsto, tiempo = {}, {}
        for a, b in partes.split(x, y):
            for k, v in versiones.items():
                r = m.predict_table(v, x[a], y[a], x[b], tarea,
                                    **({"classes": clases} if clases else {}))
                previsto.setdefault(k, []).append(r.arrays["proba" if clases else "prediction"])
                tiempo[k] = tiempo.get(k, 0) + r.seconds
            simples = {"lineal": make_pipeline(StandardScaler(), LogisticRegression(
                max_iter=2000) if clases else RidgeCV(np.logspace(-3, 3, 13))),
                "bosque": (RandomForestClassifier if clases else RandomForestRegressor)(
                    500, random_state=0)}
            for k, s in simples.items():
                s.fit(x[a], y[a])
                previsto.setdefault(k, []).append(s.predict_proba(x[b]) if clases
                                                  else s.predict(x[b]))
        real = np.concatenate([y[b] for _, b in partes.split(x, y)])
        _fila("%s: %s" % ("clasificar" if clases else "regresión", nombre),
              ["%s" % k for k in previsto], 40)
        previsto = {k: np.concatenate(p) for k, p in previsto.items()}
        if clases:
            error = {k: log_loss(real, p, labels=range(clases)) for k, p in previsto.items()}
            _fila("  acierto", ["%.3f" % accuracy_score(real, p.argmax(1))
                                for p in previsto.values()], 40)
        else:
            error = {k: float(np.sqrt(np.mean((real - p) ** 2)) / real.std())
                     for k, p in previsto.items()}
        _fila("  pérdida logarítmica" if clases else "  RMSE / desviación típica",
              ["%.3f" % e for e in error.values()], 40)
        _fila("  segundos por parte", ["%.1f" % (t / 3) for t in tiempo.values()], 40)
        for k, e in error.items():
            total.setdefault(tarea, {}).setdefault(k, []).append(e)
    return {t: {k: float(np.mean(e)) for k, e in d.items()} for t, d in total.items()}


# -- series: cinco orígenes por serie ------------------------------------------------------------

def _series():
    import statsmodels.api as sm
    d = sm.datasets
    co2 = d.co2.load_pandas().data["co2"].interpolate().resample("MS").mean()
    macro = d.macrodata.load_pandas().data
    nino = d.elnino.load_pandas().data.set_index("YEAR").to_numpy(float).ravel()
    out = {"CO2 mensual": (co2.to_numpy(float), 12, 24),
           "El Niño mensual": (nino, 12, 24),
           "manchas solares": (d.sunspots.load_pandas().data["SUNACTIVITY"].to_numpy(float), 11,
                               11),
           "PIB trimestral": (macro["realgdp"].to_numpy(float), 4, 8),
           "paro trimestral": (macro["unemp"].to_numpy(float), 4, 8)}
    rng = np.random.default_rng(11)          # inventadas: seguro que ningún modelo las ha visto
    for i, m in enumerate((7, 12, 24)):
        t = np.arange(400)
        ruido = np.zeros(400)
        for j in range(1, 400):
            ruido[j] = .7 * ruido[j - 1] + rng.normal()
        forma = rng.normal(size=m).cumsum()
        out["inventada %d (periodo %d)" % (i + 1, m)] = (
            50 + .03 * t + 3 * (forma - forma.mean())[t % m] + ruido, m, 2 * m)
    return out


def series(m, versiones):
    """``({modelo: MASE medio}, {modelo: cobertura del intervalo del 80 %})``."""
    mase, dentro = {}, {}
    for nombre, (y, periodo, h) in _series().items():
        cortes = [len(y) - h - k * max(1, h // 2) for k in range(5)]
        escala = np.mean(np.abs(y[periodo:cortes[-1]] - y[:cortes[-1] - periodo]))
        real = np.stack([y[c:c + h] for c in cortes])
        error = {"ingenuo est.": np.stack([np.resize(y[c - periodo:c], h) for c in cortes])}
        for k, v in versiones.items():
            r = m.predict_series(v, [api.Series(y[:c]) for c in cortes], h,
                                 quantiles=[.1, .5, .9])
            q = r.arrays["quantiles"]
            error[k] = q[:, :, 1]
            dentro.setdefault(k, []).append(((real >= q[:, :, 0]) & (real <= q[:, :, 2])).mean())
        error = {k: float(np.abs(real - p).mean() / escala) for k, p in error.items()}
        if not mase:
            _fila("MASE", list(error))
        _fila(nombre, ["%.3f" % e for e in error.values()])
        for k, e in error.items():
            mase.setdefault(k, []).append(e)
    return ({k: float(np.mean(e)) for k, e in mase.items()},
            {k: float(np.mean(e)) for k, e in dentro.items()})


# -- imágenes: los dibujos de usuario de macOS -------------------------------------------------

DIBUJOS = "/Library/User Pictures"
# lo que se ve en cada foto, con las clases de ImageNet que valen; escrito antes de mirar qué
# decía ningún modelo. Lo que no tiene clase en ImageNet no está
CONOCIDAS = {
    "Eagle": "bald eagle", "Owl": "owl", "Parrot": "macaw|cockatoo|lorikeet|African grey",
    "Penguin": "penguin", "Zebra": "zebra", "Yellow Daisy": "daisy", "Drum": "drum",
    "Guitar": "guitar", "Piano": "piano|upright", "Violin": "violin", "Baseball": "baseball",
    "Basketball": "basketball", "Bowling": "bowling|ninepin|tenpin", "Golf": "golf ball",
    "Hockey": "puck", "Soccer": "soccer ball", "Tennis": "tennis ball"}


def dibujos(carpeta):
    """``{(categoría, nombre): foto}``; vacío si no es un Mac o no están."""
    from PIL import Image
    out = {}
    for ruta in sorted(glob.glob(os.path.join(DIBUJOS, "*", "*.heic"))):
        nombre = os.path.splitext(os.path.basename(ruta))[0]
        jpg = os.path.join(carpeta, nombre + ".jpg")
        r = subprocess.run(["sips", "-s", "format", "jpeg", ruta, "--out", jpg],
                           capture_output=True, check=False)
        if r.returncode == 0:
            with Image.open(jpg) as f:
                out[os.path.basename(os.path.dirname(ruta)), nombre] = np.asarray(
                    f.convert("RGB"))
    return out


def conocidas(m, versiones, fotos):
    """``{modelo: (aciertos a la primera, entre las cinco primeras)}``."""
    usa = [(n, f) for (_, n), f in fotos.items() if n in CONOCIDAS]
    out = {}
    for k, v in versiones.items():
        r = m.predict_images(v, [f for _, f in usa])
        orden = np.argsort(-r.arrays["proba"], axis=1)[:, :5]
        bien = np.array([[bool(re.search(CONOCIDAS[n], r.data["labels"][j], re.I)) for j in fila]
                         for (n, _), fila in zip(usa, orden)])
        out[k] = float(bien[:, 0].mean()), float(bien.any(1).mean())
        fallos = ["%s → %s" % (n, r.data["labels"][fila[0]].split(",")[0])
                  for (n, _), fila, b in zip(usa, orden, bien) if not b[0]]
        _fila(k, ["a la primera %.2f" % out[k][0], "entre cinco %.2f" % out[k][1],
                  "de %d" % len(usa), "falla: " + "; ".join(fallos)])
    return out


def _vistas(foto, rng, n):
    """Trozos al azar de una foto, girados, con otro brillo y a veces en espejo."""
    from PIL import Image
    im, out = Image.fromarray(foto), []
    for _ in range(n):
        lado = int(min(im.size) * rng.uniform(.45, .8))
        x, y = (int(rng.uniform(0, s - lado)) for s in im.size)
        v = im.rotate(rng.uniform(-25, 25)).crop((x, y, x + lado, y + lado)).resize((256, 256))
        a = np.asarray(v, dtype=float) * rng.uniform(.6, 1.3)
        out.append(np.clip(a[:, ::-1] if rng.random() < .5 else a, 0, 255).astype(np.uint8))
    return out


def rasgos(m, versiones, fotos):
    """``{modelo: {prueba: acierto}}`` de un clasificador lineal sobre las características."""
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneOut, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lineal = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=3000))
    rng = np.random.default_rng(5)
    x, y = load_digits(return_X_y=True)
    x, y = x[:900], y[:900]
    grandes = [np.repeat(np.kron(a.reshape(8, 8) / 16 * 255, np.ones((28, 28)))[:, :, None], 3,
                         2).astype(np.uint8) for a in x]
    nombres = list(fotos)
    ver = [(i, v) for i, k in enumerate(nombres) for v in _vistas(fotos[k], rng, 10)]
    de, es = np.array([i for i, _ in ver]), np.arange(len(ver)) % 10 < 4
    clase = np.array([c for c, _ in nombres])
    saca = {k: (lambda ims, v=v: m.embed_images(v, ims).arrays["embedding"])
            for k, v in versiones.items()}
    # la referencia: los píxeles, en pequeño
    saca["píxeles"] = lambda ims: np.stack([a[::a.shape[0] // 16, ::a.shape[1] // 16][:16, :16]
                                            .ravel() for a in ims]).astype(float)
    out = {}
    for k, f in saca.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e = f(grandes)
            out[k] = {"dígitos": lineal().fit(e[:300], y[:300]).score(e[300:], y[300:])}
            if fotos:
                e = f([v for _, v in ver])
                out[k]["qué foto es"] = lineal().fit(e[es], de[es]).score(e[~es], de[~es])
                p = cross_val_predict(lineal(), f(list(fotos.values())), clase, cv=LeaveOneOut())
                out[k]["de qué tema"] = float((p == clase).mean())
        _fila(k, ["%s %.3f" % p for p in out[k].items()])
    return out
