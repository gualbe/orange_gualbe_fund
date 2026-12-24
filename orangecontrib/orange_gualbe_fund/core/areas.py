# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""En qué áreas dicen sus autores que vale un modelo de Hugging Face.

No hay un campo para eso: solo etiquetas libres y los conjuntos con los que se entrenó. Aquí se
reconocen unas cuantas, siempre enteras. Nunca se mira el nombre del modelo ni su descripción: si
no se reconoce nada, no se dice nada.
"""
(GENERAL, HEALTH, BIOLOGY, CHEMISTRY, FINANCE, ENERGY, CLIMATE, PHYSICS, COMMERCE, TRANSPORT,
 COMPUTING, DOCUMENTS) = AREAS = (
    "general", "health", "biology", "chemistry", "finance", "energy", "climate", "physics",
    "commerce", "transport", "computing", "documents")
# De dónde sale cada área
TAGS, DATA, FAMILY, REVIEWED = "tags", "data", "family", "reviewed"

_TAGS = {
    HEALTH: "medical medicine health healthcare clinical biomedical pathology histology radiology "
            "dermatology ophthalmology cardiology oncology cancer mri neuroimaging medical-imaging "
            "chest-x-ray diabetes heart-disease ppg photoplethysmography",
    BIOLOGY: "biology bioinformatics genomics omics rna-seq protein proteins ecology species animals "
             "plants fungi wildlife wildlife-datasets evolutionary-biology",
    CHEMISTRY: "chemistry molecules materials materials-science drug-discovery",
    FINANCE: "finance financial quantitative-finance quantitative-trading algorithmic-trading "
             "high-frequency-trading trading stock-market stock-prediction stock-price-prediction "
             "candlestick credit-risk anti-money-laundering fraud-detection insurance actuarial",
    ENERGY: "energy electricity power-markets renewable-energy solar-energy solar-power "
            "photovoltaic wind-energy wind-power",
    CLIMATE: "climate weather precipitation earth-observation remote-sensing satellite "
             "satellite-imagery geospatial geolocation seismology earthquake mineralogy hydrology "
             "oceanography agriculture digital-agriculture crop-yield-estimation",
    PHYSICS: "physics astrophysics astronomy aerodynamics heat-transfer engineering manufacturing "
             "industrial industrial-ai predictive-maintenance robotics",
    COMMERCE: "e-commerce ecommerce fashion retail",
    TRANSPORT: "transportation mobility aviation traffic",
    COMPUTING: "observability mlops cybersecurity smart-contracts",
    DOCUMENTS: "legal document-ai document-analysis document-classification office-automation"}
_AREA_OF = {t: area for area, words in _TAGS.items() for t in words.split()}
_AREA_OF_DATA = {"sat-493m": CLIMATE, "imageomics/treeoflife-10m": BIOLOGY,
                 "imageomics/treeoflife-200m": BIOLOGY, "inat21": BIOLOGY}

_GENERAL_TAGS = set(
    "foundation-model foundation-models pretrained-models tabular-foundation-model "
    "tabular-foundation-models time-series-foundation-model time-series-foundation-models "
    "in-context-learning prior-data-fitted-network prior-data-fitted-networks".split())
# Conjuntos grandes y variados, no de un área
_GENERAL_DATA = set(
    "imagenet imagenet-1k imagenet-12k imagenet-21k imagenet-22k ilsvrc/imagenet-1k webli "
    "lvd-142m lvd-1689m coyo-700m mlfoundations/datacomp-pools mlfoundations/t4-full "
    "autogluon/chronos-datasets salesforce/giftevalpretrain salesforce/gifteval-pretrain "
    "salesforce/lotsa-data autonlab/timeseries-pile thuml/utsd".split())
# Familias generalistas que no lo dicen: (quien las publica, etiqueta). Hacen falta los dos, porque
# la etiqueta es la arquitectura y la llevan también modelos ajustados por otros a una sola cosa.
_FAMILIES = {(author, tag) for author, tags in {
    "timm": "timm open-clip",
    "facebook": "dino dinov2 dinov2-with-registers dinov3 perception-encoder",
    "google": "siglip siglip2 timesfm tipsv2", "openai": "clip", "laion": "clip open-clip",
    "apple": "clip open-clip", "ofa-sys": "chinese-clip", "maple728": "time-moe",
    "autogluon": "tabular-classification tabular-regression",
    "stable-ai": "tabular-classification tabular-regression"}.items() for tag in tags.split()}
# Generalistas que además nombran áreas concretas
_BROAD = {("prior-labs", "tabular-classification"), ("prior-labs", "tabular-regression"),
          ("datadog", "foundation-models")}
# Revisados: los publica una familia generalista y ellos (o el original del que salen) no lo son.
# Imágenes de satélite, de personas y de conducción
_NOT_GENERAL = {"facebook/dinov3-vitl16-pretrain-sat493m": CLIMATE,
                "facebook/dinov3-vit7b16-pretrain-sat493m": CLIMATE,
                "facebook/sapiens2-": None, "qwen/qwen-drive-": None}


def _plain(tag):
    return tag.strip().casefold().replace(" ", "-").replace("_", "-")


def areas_of(repo, tags):
    """``{área: de dónde sale}``, en el orden de ``AREAS``; vacío si no se reconoce ninguna.

    ``foundation-model`` y similares los llevan también modelos de una sola cosa: con un área
    concreta, no bastan para decir que es generalista.
    """
    tags = [t for t in tags if isinstance(t, str)]
    words = {_plain(t) for t in tags if ":" not in t}
    data = {_plain(t[8:]) for t in tags if t.startswith("dataset:")}
    found = {_AREA_OF_DATA[d]: DATA for d in data if d in _AREA_OF_DATA}
    found.update({_AREA_OF[w]: TAGS for w in words if w in _AREA_OF})
    # una conversión a otro formato es el mismo modelo: cuenta quien publicó el original
    origins = [repo] + [t[21:] for t in tags if t.startswith("base_model:quantized:")]
    bases = [repo.casefold()] + [t.split(":")[-1].casefold() for t in tags
                                 if t.startswith("base_model:")]
    special = [a for name, a in _NOT_GENERAL.items() if any(b.startswith(name) for b in bases)]
    found.update({a: FAMILY for a in special if a and a not in found})
    keys = {(o.split("/")[0].casefold(), w) for o in origins for w in words}
    if data & _GENERAL_DATA:
        found[GENERAL] = DATA
    elif keys & _BROAD:
        found[GENERAL] = FAMILY
    elif not found and words & _GENERAL_TAGS:
        found[GENERAL] = TAGS
    elif not found and not special and keys & _FAMILIES:
        found[GENERAL] = FAMILY
    return {a: found[a] for a in AREAS if a in found}
