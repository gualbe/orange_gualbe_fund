# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Genera ``core/catalog.json``: lo escrito y revisado aquí, más tamaños y huellas de los ficheros.

    python3 assets/generar_catalogo.py

Solo pide a Hugging Face los metadatos del commit fijado (no descarga ningún modelo). Para
actualizar uno, se cambia su commit aquí, se revisan sus condiciones y se vuelve a ejecutar.
Lo que sale de convertir un ``.ckpt`` (``CONVERTIDOS``) lo mide ``assets/verificar_motor.py``.
"""
import json
import os
import urllib.request
from datetime import date

DESTINO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "orangecontrib",
                       "orange_gualbe_fund", "core", "catalog.json")
HF = "https://huggingface.co/"


def t(en, es):
    return {"en": en, "es": es}


LICENCIAS = {
    "apache": dict(id="apache-2.0", name="Apache-2.0", restricted=False,
                   url="https://www.apache.org/licenses/LICENSE-2.0"),
    "bsd3": dict(id="bsd-3-clause", name="BSD-3-Clause", restricted=False,
                 url="https://opensource.org/license/bsd-3-clause"),
    "timesfm": dict(
        id="timesfm-non-commercial-license-v1.0", name="TimesFM Non-Commercial License v1.0",
        restricted=True, url=HF + "google/timesfm-3.0-pytorch/blob/main/LICENSE",
        summary=t("Only for testing, evaluation or research not tied to commercial gain. Its "
                  "predictions cannot be used for commercial or production purposes either. "
                  "You cannot share the model or any fine-tuned version of it.",
                  "Solo para pruebas, evaluación o investigación sin fin comercial. Tampoco sus "
                  "predicciones se pueden usar con fines comerciales ni en producción. No se "
                  "puede compartir el modelo ni ninguna versión ajustada a partir de él.")),
    "tabfm": dict(
        id="tabfm-non-commercial-v1.0", name="TabFM Non-Commercial License v1.0",
        restricted=True, url=HF + "google/tabfm-1.1.0-pytorch/blob/main/LICENSE",
        summary=t("Only for testing, evaluation or research not tied to commercial gain. Its "
                  "predictions cannot be used for commercial or production purposes either. "
                  "You cannot share the model or any fine-tuned version of it.",
                  "Solo para pruebas, evaluación o investigación sin fin comercial. Tampoco sus "
                  "predicciones se pueden usar con fines comerciales ni en producción. No se "
                  "puede compartir el modelo ni ninguna versión ajustada a partir de él.")),
    "tabpfn35": dict(
        id="tabpfn-3-5-license-v1.0", name="TABPFN-3.5 Non-Commercial License v1.0",
        restricted=True, url=HF + "Prior-Labs/tabpfn_3_5/blob/main/LICENSE",
        summary=t("Not for consumers: accepting it means declaring that you act for professional "
                  "purposes. Only for testing, evaluation or research not tied to commercial "
                  "gain. Its predictions cannot be used to train a competing model.",
                  "No es para consumidores: aceptarla es declarar que actúas con fines "
                  "profesionales. Solo para pruebas, evaluación o investigación sin fin "
                  "comercial. Sus predicciones no se pueden usar para entrenar un modelo "
                  "competidor.")),
    "tabpfn3": dict(
        id="tabpfn-3-license-v1.0", name="TABPFN-3 Non-Commercial License v1.0",
        restricted=True, url=HF + "Prior-Labs/tabpfn_3/blob/main/LICENSE",
        summary=t("Not for consumers: accepting it means declaring that you act for professional "
                  "purposes. Only for testing, evaluation or research not tied to commercial "
                  "gain. Its predictions cannot be used to train a competing model.",
                  "No es para consumidores: aceptarla es declarar que actúas con fines "
                  "profesionales. Solo para pruebas, evaluación o investigación sin fin "
                  "comercial. Sus predicciones no se pueden usar para entrenar un modelo "
                  "competidor.")),
    "dinov3": dict(
        id="dinov3-license", name="DINOv3 License", restricted=True,
        url="https://ai.meta.com/resources/models-and-libraries/dinov3-license",
        summary=t("Meta's own licence. If you share the model or something made from it, you "
                  "must do so under the same terms and with a copy of them. If you publish "
                  "research done with it, you must say so. Some uses are forbidden, such as "
                  "military ones: read the full text.",
                  "Licencia propia de Meta. Si compartes el modelo o algo hecho a partir de él, "
                  "ha de ser con las mismas condiciones y una copia de ellas. Si publicas "
                  "investigación hecha con él, debes decirlo. Hay usos prohibidos, como los "
                  "militares: lee el texto completo.")),
    "ccbync": dict(
        id="cc-by-nc-4.0", name="CC-BY-NC-4.0", restricted=True,
        url="https://creativecommons.org/licenses/by-nc/4.0/legalcode",
        summary=t("You can use, change and share it naming its authors, but never for "
                  "commercial purposes.",
                  "Se puede usar, cambiar y compartir citando a sus autores, pero nunca con "
                  "fines comerciales.")),
}

SERIES_PUBLICAS = t("Public time series collections, among them the GIFT-Eval pretraining set",
                    "Colecciones públicas de series, entre ellas la de preentrenamiento de GIFT-Eval")
AVISO_CH2 = t("Its authors declare a partial overlap with a known benchmark: its results with "
              "public series may be too good.",
              "Sus autores declaran un solape parcial con un banco de pruebas conocido: con series "
              "públicas, sus resultados pueden ser demasiado buenos.")
IMAGENET = t("ImageNet-1k", "ImageNet-1k")
# Áreas (core/areas.py), revisadas a mano por aquello con lo que se entrenó cada modelo. TabPFN es
# generalista y su página nombra además esas áreas.
GENERAL = ["general"]
TABPFN = GENERAL + ["health", "biology", "chemistry", "finance", "climate", "documents"]

CHRONOS3 = dict(family="Chronos-3", areas=GENERAL, data="series", tasks=["forecast"], licence="apache",
                adapter="chronos", options=dict(generation=3),
                files=["config.json", "model.safetensors"],
                limits=dict(max_context=32768, max_horizon=1024),
                trained_on=t("Public and synthetic time series (the full list is on its page)",
                             "Series públicas y sintéticas (la lista completa está en su página)"),
                notes=t("Covariates and 103 quantiles. It cannot be fine-tuned yet.",
                        "Covariables y 103 cuantiles. Todavía no se puede ajustar."))
CHRONOS2 = dict(CHRONOS3, family="Chronos-2", can_tune=True, options=dict(generation=2),
                trained_on=SERIES_PUBLICAS, limits=dict(max_context=8192, max_horizon=1024),
                notes=AVISO_CH2)
DINOV2 = dict(family="DINOv2", areas=GENERAL, data="image", tasks=["embedding"], licence="apache",
              adapter="dinov2", can_tune=True,
              files=["config.json", "model.safetensors", "preprocessor_config.json"],
              trained_on=t("142 million images without labels (LVD-142M)",
                           "142 millones de imágenes sin etiquetas (LVD-142M)"),
              notes=t("General-purpose image features.",
                      "Representación general de imágenes."))
TIMM = dict(data="image", areas=GENERAL, tasks=["classification", "embedding"], licence="apache",
            adapter="timm", can_tune=True, files=["config.json", "model.safetensors"],
            trained_on=IMAGENET)

MODELOS = [
    dict(key="tabiclv2", areas=GENERAL, name="TabICLv2", family="TabICL", data="table",
         tasks=["classification", "regression"], repo="jingang/TabICL",
         commit="4dcd344ece2c00be9e831fdd35bed57b5ad83e19", licence="bsd3", adapter="tabicl",
         can_tune=True, limits=dict(min_rows=300, max_rows=100000, max_columns=100),
         files={"tabicl-classifier-v2-20260212.ckpt": "classifier",
                "tabicl-regressor-v2-20260212.ckpt": "regressor"},
         trained_on=t("Only synthetic tables", "Solo tablas sintéticas"),
         notes=t("Works best with 300 to 100,000 rows. It loses quality with many more than 100 "
                 "columns.", "Funciona mejor con entre 300 y 100.000 filas. Pierde calidad con "
                 "mucho más de 100 columnas.")),
    dict(CHRONOS3, key="chronos-3-tiny", name="Chronos-3 tiny", repo="amazon/chronos-3-tiny",
         commit="54f1ce6f9b179e4d276c025ba91ccb17c93df235"),
    dict(CHRONOS3, key="chronos-3-mini", name="Chronos-3 mini", repo="amazon/chronos-3-mini",
         commit="beab35ff4ac40b6a0c1c814cc2911c87af64cc2f"),
    dict(CHRONOS3, key="chronos-3-small", name="Chronos-3 small", repo="amazon/chronos-3-small",
         commit="970fce788f2d59b637d65c748afc6e6ee580a14c"),
    dict(CHRONOS3, key="chronos-3-base", name="Chronos-3 base", repo="amazon/chronos-3-base",
         commit="b65dbfd2bd25406babf520e5da5a13a5e94beca2"),
    dict(CHRONOS2, key="chronos-2", name="Chronos-2", repo="amazon/chronos-2",
         commit="915ec4364a8c2ad819c5cbfaf17fb092943969b0"),
    dict(CHRONOS2, key="chronos-2-small", name="Chronos-2 small",
         repo="autogluon/chronos-2-small", commit="ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a"),
    dict(DINOV2, key="dinov2-small", name="DINOv2 small", repo="facebook/dinov2-small",
         commit="ed25f3a31f01632728cabb09d1542f84ab7b0056"),
    dict(DINOV2, key="dinov2-base", name="DINOv2 base", repo="facebook/dinov2-base",
         commit="f9e44c814b77203eaa57a6bdbbd535f21ede1415"),
    dict(key="siglip2-base", areas=GENERAL, name="SigLIP 2 base", family="SigLIP 2", data="image",
         tasks=["zero-shot", "embedding"], repo="google/siglip2-base-patch16-224",
         commit="75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2", licence="apache", adapter="siglip",
         files=["config.json", "model.safetensors", "preprocessor_config.json",
                "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"],
         trained_on=t("Images from the web with their texts (WebLI)",
                      "Imágenes de la web con sus textos (WebLI)"),
         notes=t("Classifies from the names of the classes, without examples.",
                 "Clasifica a partir de los nombres de las clases, sin ejemplos.")),
    dict(TIMM, key="mobilenetv4-small", name="MobileNetV4 small", family="MobileNetV4",
         repo="timm/mobilenetv4_conv_small.e2400_r224_in1k",
         commit="331fb803779522b685cf942e15f914fb6741c1eb"),
    dict(TIMM, key="efficientnet-b0", name="EfficientNet-B0", family="EfficientNet",
         repo="timm/efficientnet_b0.ra_in1k", commit="1b5383e5f79cc0f7fc067e372f8f26a5fa73f26a"),
    dict(TIMM, key="vit-tiny", name="ViT-Tiny", family="ViT",
         repo="timm/vit_tiny_patch16_224.augreg_in21k",
         commit="3d5f75e2fe58abe541d5651356278a1df3fd3ab3",
         trained_on=t("ImageNet-21k", "ImageNet-21k")),
    dict(TIMM, key="resnet-50", name="ResNet-50", family="ResNet", repo="timm/resnet50.a1_in1k",
         commit="767268603ca0cb0bfe326fa87277f19c419566ef"),
    # -- uso restringido: hay que aceptar sus condiciones ---------------------------------
    dict(key="timesfm-3", areas=GENERAL, name="TimesFM 3.0", family="TimesFM", data="series",
         tasks=["forecast"], repo="google/timesfm-3.0-pytorch",
         commit="297aa8f81ab7e152fa70c00de64e2da596d50572", licence="timesfm",
         adapter="timesfm3", files=["config.json", "model.safetensors"],
         forbids=["distribution"], limits=dict(max_context=15360, max_horizon=1024),
         trained_on=t("GIFT-Eval pretraining set, Wikipedia page views, Google Trends and "
                      "synthetic series", "Conjunto de preentrenamiento de GIFT-Eval, visitas de "
                      "Wikipedia, Google Trends y series sintéticas"),
         notes=t("Several variables and covariates; 9 quantiles.",
                 "Varias variables y covariables; 9 cuantiles.")),
    dict(key="tabfm-1.1", areas=GENERAL, name="TabFM 1.1", family="TabFM", data="table",
         tasks=["classification", "regression"], repo="google/tabfm-1.1.0-pytorch",
         commit="d7cfd3b8d184d7c8fed4210aeba9e1c967d45f2a", licence="tabfm", adapter="tabfm",
         files=["classification/config.json", "classification/model.safetensors",
                "regression/config.json", "regression/model.safetensors"],
         forbids=["distribution"], limits=dict(max_columns=500, max_classes=10),
         trained_on=t("Only synthetic tables", "Solo tablas sintéticas"),
         notes=t("Up to 10 classes and 500 columns. Much slower than TabICL, above all without a "
                 "GPU.", "Hasta 10 clases y 500 columnas. Mucho más lento que TabICL, sobre todo "
                 "sin GPU.")),
    dict(key="tabpfn-3.5-fast", areas=TABPFN, name="TabPFN-3.5 Fast", family="TabPFN", data="table",
         tasks=["classification", "regression"], repo="Prior-Labs/tabpfn_3_5",
         commit="06bf2ba35c80a92a3b9abb436b99cf49e7a0365e", licence="tabpfn35",
         adapter="tabpfn", access="login", files=["tabpfn-v3.5-fast-20260909.safetensors"],
         options=dict(version="v3.5-fast"), forbids=["distillation"],
         trained_on=t("Only synthetic tables", "Solo tablas sintéticas"),
         notes=t("Its authors ask you to sign in, once, in the browser.",
                 "Sus autores piden iniciar sesión, una vez, en el navegador.")),
    dict(key="tabpfn-3", areas=TABPFN, name="TabPFN-3", family="TabPFN", data="table",
         tasks=["classification", "regression"], repo="Prior-Labs/tabpfn_3",
         commit="24a16a89d245878b846555110985634aa2e656d7", licence="tabpfn3", adapter="tabpfn",
         access="login", files={"tabpfn-v3-classifier-v3_default.ckpt": "classifier",
                                "tabpfn-v3-regressor-v3_default.ckpt": "regressor"},
         options=dict(version="v3"), forbids=["distillation"],
         limits=dict(max_rows=1000000, max_columns=2000),
         trained_on=t("Only synthetic tables", "Solo tablas sintéticas"),
         notes=t("Its authors ask you to sign in, once, in the browser.",
                 "Sus autores piden iniciar sesión, una vez, en el navegador.")),
    dict(TIMM, key="dinov3-vit-small", name="DINOv3 ViT-S", family="DINOv3",
         tasks=["embedding"], repo="timm/vit_small_patch16_dinov3.lvd1689m",
         commit="3bf4720a82ec2066db88137180ff1f83a675cef0", licence="dinov3",
         trained_on=t("1,689 million images without labels (LVD-1689M)",
                      "1.689 millones de imágenes sin etiquetas (LVD-1689M)")),
    dict(TIMM, key="convnextv2-nano", name="ConvNeXt V2 nano", family="ConvNeXt V2",
         repo="timm/convnextv2_nano.fcmae_ft_in22k_in1k",
         commit="aacb23b94d2adf0b206df6c8a75798b672183d6d", licence="ccbync",
         trained_on=t("ImageNet-22k and ImageNet-1k", "ImageNet-22k e ImageNet-1k")),
]

# Huellas de lo que deja la conversión de cada .ckpt con el motor fijado, y sus parámetros
CONVERTIDOS = {
    "tabicl-classifier-v2-20260212.ckpt": {
        "classifier.safetensors":
            "7e2d14177de3ca993b9810595c82fd49cd2c889d0baf078287b7790b018ee46b",
        "classifier.json":
            "8f4067cf319c443dd04108ba75893a1cd8459499ab8f9661643ccca49666b3cd",
    },
    "tabicl-regressor-v2-20260212.ckpt": {
        "regressor.safetensors":
            "fc9044b8d5e8b71d4fe9f5381789d13e633542514d88923a473e09be696dd4c1",
        "regressor.json":
            "3c6913a8b0f85098908174f8df8ad536cd945df8b7e181e9c854f7c8f088dddb",
    },
}
PARAMETROS = {"tabiclv2": 56097249, "tabfm-1.1": 822513527}    # los dos juntos


def pide(url):
    r = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible)"})
    with urllib.request.urlopen(r, timeout=60) as f:
        return json.load(f)


def main():
    salida = []
    for m in MODELOS:
        m = dict(m)
        meta = pide("%sapi/models/%s/revision/%s?blobs=true" % (HF, m["repo"], m["commit"]))
        assert meta["sha"] == m["commit"], m["repo"]
        remotos = {s["rfilename"]: s for s in meta["siblings"]}
        ficheros = []
        for ruta in m["files"]:
            s = remotos[ruta]
            f = {"path": ruta, "size": s["size"],
                 "digest": s["lfs"]["sha256"] if s.get("lfs") else "git:" + s["blobId"]}
            if isinstance(m["files"], dict) and m["adapter"] == "tabicl":
                f.update(name=m["files"][ruta], convert="tabicl",
                         converted=CONVERTIDOS.get(ruta, {}))
            elif isinstance(m["files"], dict):
                f.update(name=m["files"][ruta], convert="tabpfn")
            ficheros.append(f)
        m["files"] = ficheros
        textos = [s["blobId"] for n, s in remotos.items() if n.upper().startswith("LICENSE")]
        if LICENCIAS[m["licence"]]["restricted"]:
            m["licence"] = {"ref": m["licence"], "text_id": textos[0] if textos else m["commit"]}
        m["published"] = meta["lastModified"][:10]
        m["parameters"] = (meta.get("safetensors") or {}).get("total") or PARAMETROS.get(m["key"])
        salida.append(m)
        print("%-20s %8.1f MB  %s" % (m["key"], sum(f["size"] for f in ficheros) / 1e6,
                                      m["parameters"]))
    with open(DESTINO, "w", encoding="utf-8") as f:
        json.dump({"updated": date.today().isoformat(), "licences": LICENCIAS,
                   "models": salida}, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
