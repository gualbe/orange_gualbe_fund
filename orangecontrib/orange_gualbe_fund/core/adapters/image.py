# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""Lo común a los modelos de imágenes: leerlas, por tandas y sin que una mala las pare todas."""
import numpy as np

from .base import Adapter, ModelError, batches, probabilities

FEW = 24                      # con menos imágenes no compensa la GPU
MAX_PIXELS = 200_000_000


class ImageAdapter(Adapter):
    data = "image"
    OPTIONS = {"batch_size": int}

    def wants_gpu(self, gpu, options, params, arrays):
        return len(params.get("paths") or arrays) >= FEW

    @staticmethod
    def _open(source):
        from PIL import Image, ImageOps
        if isinstance(source, np.ndarray):
            if source.ndim != 3 or source.shape[2] != 3 or source.dtype != np.uint8:
                raise ValueError("not an RGB image")
            return Image.fromarray(source)
        Image.MAX_IMAGE_PIXELS = MAX_PIXELS
        with Image.open(source) as image:
            return ImageOps.exif_transpose(image).convert("RGB")      # como se ve, no como se guardó

    def run(self, model, params, arrays, ctx, work):
        """Aplica ``work(imágenes) -> {nombre: filas}`` por tandas.

        Una imagen que no se puede abrir queda con NaN y sale en ``failures`` con su causa.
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
                    images.append(self._open(paths[i] if paths is not None
                                             else arrays["image/%d" % i]))
                    rows.append(i)
                except Exception as e:  # pylint: disable=broad-except
                    failures.append([i, "%s: %s" % (type(e).__name__, str(e)[:200])])
            if not images:
                continue
            with torch.inference_mode():
                parts = {k: v.float().cpu().numpy() for k, v in work(images).items()}
            for k, v in parts.items():
                if k not in out:
                    out[k] = np.full((n, v.shape[1]), np.nan, dtype=np.float32)
                out[k][rows] = v
        if not out:
            raise ModelError("None of the images can be opened: {}", failures[0][1])
        ok = np.ones(n, dtype=bool)
        ok[[i for i, _ in failures]] = False
        if any(not np.isfinite(v[ok]).all() for v in out.values()):
            raise ModelError("The model returned predictions that are not numbers.")
        if "proba" in out:
            proba = np.full(out["proba"].shape, np.nan)
            proba[ok] = probabilities(out["proba"][ok])
            out["proba"] = proba
        ctx.progress("Computing…", n, n)
        return {"failures": failures}, out
