# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Lo común a los modelos de imágenes: leerlas, por tandas y sin que una mala las pare todas."""
import numpy as np

from ...i18n import LocalizedMessage
from .base import Adapter, ModelError, batches, probabilities

FEW = 24                      # con menos imágenes no compensa la GPU
MAX_PIXELS = 200_000_000
HEIC = (".heic", ".heif", ".hif")


def why_not(source, error):
    """Por qué no se puede abrir una imagen: ``(texto, argumentos)``, para enseñarlo."""
    from PIL import Image, UnidentifiedImageError
    name = source.lower() if isinstance(source, str) else ""
    if isinstance(error, FileNotFoundError):
        return "The file does not exist.", ()
    if isinstance(error, PermissionError):
        return "The file cannot be read: it is protected.", ()
    if isinstance(error, IsADirectoryError):
        return "It is a folder, not an image.", ()
    if isinstance(error, Image.DecompressionBombError):
        return "The image is too large: up to {} million pixels.", (2 * MAX_PIXELS // 10 ** 6,)
    if name.endswith(HEIC) and isinstance(error, UnidentifiedImageError):
        return ("The engine cannot open this HEIC photo: convert it to JPEG, for example "
                "with Export in Preview."), ()
    if isinstance(error, UnidentifiedImageError):
        return "It is not an image, or its format is not supported.", ()
    return "The image is damaged: {}", ("%s: %s" % (type(error).__name__, str(error)[:120]),)


def thumbnails(paths, size, ctx):
    """``(fallos, píxeles)``: cada imagen reducida a ``size`` × ``size`` × 3, en una fila."""
    out, failures = np.full((len(paths), size * size * 3), np.nan, dtype=np.float32), []
    for i, path in enumerate(paths):
        if i % 16 == 0:
            ctx.progress("Reading the images…", i, len(paths))
        try:
            image = ImageAdapter._open(path)      # pylint: disable=protected-access
            out[i] = np.asarray(image.resize((size, size), 2), dtype=np.float32).ravel()
        except Exception as e:  # pylint: disable=broad-except
            text, fmt = why_not(path, e)
            failures.append([i, text, list(fmt)])
    return failures, out


class ImageAdapter(Adapter):
    data = "image"
    OPTIONS = {"batch_size": int}

    def wants_gpu(self, gpu, options, params, arrays):
        return len(params.get("paths") or arrays) >= FEW

    # -- cómo entran y salen las imágenes de cada familia --------------------------------

    def pixels(self, model, images):
        """Las imágenes, preparadas como las quiere el modelo."""
        raise NotImplementedError

    def features(self, model, pixels):
        """La representación de unas imágenes ya preparadas."""
        raise NotImplementedError

    def colours(self, model):
        """``(media, desviación)`` de cada color con las que se preparan."""
        raise NotImplementedError

    def embed(self, model, params, arrays, ctx):
        return self.run(model, params, arrays, ctx, lambda images: {
            "embedding": self.features(model, self.pixels(model, images))})

    def parts(self, net):
        """``(capas que pueden llevar LoRA, pesos de las últimas capas)``."""
        raise self._cannot()

    def fit(self, model, delta, recipe, params, arrays, ctx):
        from . import fit_image, tuning
        net, scratch = model.module, recipe["mode"] == "scratch"
        if scratch:
            names = [n for n, _ in net.named_parameters()]
            save = lambda folder: tuning.save_whole(net, folder, "model.safetensors",
                                                    params["config"], "config.json")
        else:
            change, names = tuning.attach(net, recipe, *self.parts(net), delta)
            save = change.save
        return fit_image.ImageProblem(self, model, names, recipe, params, arrays, ctx,
                                      scratch), save

    @staticmethod
    def _open(source):
        from PIL import Image, ImageOps
        if isinstance(source, np.ndarray):
            if source.ndim != 3 or source.shape[2] != 3 or source.dtype != np.uint8:
                raise ValueError("not an RGB image")
            return Image.fromarray(source)
        Image.MAX_IMAGE_PIXELS = MAX_PIXELS
        if source.lower().endswith(HEIC):               # las fotos del iPhone
            try:
                from pi_heif import register_heif_opener
                register_heif_opener()
            except ImportError:                         # un motor de antes de que se incluyera
                pass
        with Image.open(source) as image:
            return ImageOps.exif_transpose(image).convert("RGB")      # como se ve, no como se guardó

    def run(self, model, params, arrays, ctx, work):
        """Aplica ``work(imágenes) -> {nombre: filas}`` por tandas.

        Una imagen que no se puede abrir queda con NaN y sale en ``failures``: su número, y la
        causa y sus argumentos (``LocalizedMessage(causa, *argumentos)``).
        Las filas de ``proba`` suman 1.
        """
        import torch
        paths = params.get("paths")
        n = len(paths) if paths is not None else len(arrays)
        size = self.options(params).get("batch_size", 32)
        if not n:
            raise ModelError("There are no images.")
        if size < 1:
            raise ModelError("The option {} is not valid for this model.", "batch_size")
        out, failures = {}, []
        for start, end in batches(n, size):
            ctx.progress("Computing…", start, n)
            images, rows = [], []
            for i in range(start, end):
                try:
                    source = paths[i] if paths is not None else arrays["image/%d" % i]
                    images.append(self._open(source))
                    rows.append(i)
                except Exception as e:  # pylint: disable=broad-except
                    text, fmt = why_not(source, e)
                    failures.append([i, text, list(fmt)])
            if not images:
                continue
            with torch.inference_mode():
                parts = {k: v.float().cpu().numpy() for k, v in work(images).items()}
            for k, v in parts.items():
                if k not in out:
                    out[k] = np.full((n, v.shape[1]), np.nan, dtype=np.float32)
                out[k][rows] = v
        if not out:
            if params.get("strict") is False:
                return {"failures": failures}, {}
            raise ModelError("None of the images can be opened: {}",
                             LocalizedMessage(failures[0][1], *failures[0][2]))
        ok = np.ones(n, dtype=bool)
        ok[[f[0] for f in failures]] = False
        if any(not np.isfinite(v[ok]).all() for v in out.values()):
            raise ModelError("The model returned predictions that are not numbers.")
        if "proba" in out:
            proba = np.full(out["proba"].shape, np.nan)
            proba[ok] = probabilities(out["proba"][ok])
            out["proba"] = proba
        ctx.progress("Computing…", n, n)
        return {"failures": failures}, out
