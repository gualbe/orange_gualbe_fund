# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Gualberto Asencio Cortés
# Part of orange_gualbe_fund. See the LICENSE and NOTICE files for details.
"""El proceso motor: el único que carga PyTorch y los modelos.

Lo lanza ``client`` con ``python -P -s -S worker.py <ajustes en JSON>`` y sin ninguna variable de
Python en el entorno, salvo ``PYTHONHASHSEED``. Así no mira ``site-packages`` ni ``PYTHONPATH``, y
solo ve la biblioteca estándar y la carpeta del motor. Recibe peticiones por la entrada y responde
por la salida (``protocol``); lo que las bibliotecas escriban va al registro. Cuando se cierra la
entrada, porque Orange se ha cerrado o ha muerto, termina en el acto aunque esté calculando.
"""
import hashlib
import json
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import traceback
import types
from collections import OrderedDict

KEEP = 6                       # modelos cargados a la vez, como mucho…
SHARE = .25                    # …y mientras sus pesos no pasen de esta parte de la memoria
GPU_SHARE = .6                 # parte de la memoria de la GPU, si no se dice otra cosa


def _bootstrap(config):
    """Rutas de los paquetes, y el add-on sin la carpeta de Orange en la que está."""
    sys.path.extend(config["paths"])
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    space = types.ModuleType("orangecontrib")
    space.__path__ = [os.path.dirname(here)]
    sys.modules["orangecontrib"] = space


def _no_network(event, args):
    """Los datos no salen del equipo, tampoco por un descuido de una biblioteca."""
    if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
        host = args[0] if event == "socket.getaddrinfo" else args[1]
        if isinstance(host, tuple):
            host = host[0]
        if not isinstance(host, (str, bytes)) or host in (
                "", "localhost", "127.0.0.1", "::1", b"localhost") or str(host).startswith("/"):
            return
        raise PermissionError("the engine has no access to the network")


class Context:
    """Lo que un adaptador puede hacer mientras trabaja: avisar y mirar si hay que parar."""

    def __init__(self, server, message):
        self.id, self._server, self.warnings = message["id"], server, []
        self._last = 0.0

    def check(self):
        if self.id in self._server.cancelled:
            from orangecontrib.orange_gualbe_fund.core.cancel import Cancelled
            raise Cancelled()

    def progress(self, stage, done, total):
        self.check()
        now = time.monotonic()
        if now - self._last > .1 or done >= total:
            self._last = now
            self._server.send({"type": "progress", "id": self.id, "stage": stage,
                               "done": done, "total": total})

    def warn(self, key, *fmt):
        if [key, list(fmt)] not in self.warnings:
            self.warnings.append([key, list(fmt)])

    def watch(self, net):
        """Mira si hay que parar antes de cada capa. Devuelve con qué dejar de mirar."""
        import torch
        hooks = [layer.register_forward_pre_hook(lambda *a: self.check())
                 for m in net.modules() if isinstance(m, torch.nn.ModuleList) for layer in m]
        return _Hooks(hooks)


class FitContext(Context):
    """El de un entrenamiento. Mientras prepara los datos se puede cortar en cualquier momento; ya
    entrenando, parar es acabar el paso y guardar un punto."""
    training = False

    def __init__(self, server, message):
        super().__init__(server, message)
        self.gpu, self.problem = 0, None

    @property
    def stopping(self):
        return self.id in self._server.cancelled

    def check(self):
        if not self.training:
            super().check()

    def memory(self, before=0):
        """Los bytes de la GPU en el momento en que más ha usado. ``before``: antes de una pausa."""
        self.gpu = max(self.gpu, before, self._server.gpu_bytes(), getattr(self.problem, "peak", 0))
        return self.gpu

    def event(self, what):
        self._server.send({"type": "event", "id": self.id, "event": dict(
            what, gpu_bytes=self.memory(), ram_bytes=_ram(), warnings=self.warnings)})


class _Hooks:
    def __init__(self, hooks):
        self.hooks = hooks

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()


class Server:
    def __init__(self, config, inp, out):
        from orangecontrib.orange_gualbe_fund.core import protocol
        self.protocol, self.config, self.inp, self.out = protocol, config, inp, out
        self.requests, self.cancelled = queue.Queue(), set()
        self.models, self.sizes = OrderedDict(), {}
        self._writing = threading.Lock()
        self._torch = None

    def send(self, message, arrays=None):
        with self._writing:
            self.protocol.write(self.out, message, arrays)

    def listen(self):
        try:
            while True:
                message, arrays = self.protocol.read(self.inp)
                if message["type"] == "cancel":
                    self.cancelled.add(message["id"])
                else:
                    self.requests.put((message, arrays))
        except EOFError:
            self.leave(0)
        except Exception:  # pylint: disable=broad-except
            traceback.print_exc()
            self.leave(4)

    def leave(self, code):
        """Sin esperar a nadie: puede haber un cálculo largo en marcha."""
        shutil.rmtree(self.config["tmp"], ignore_errors=True)
        os._exit(code)

    def run(self):
        import platform
        self.send({"type": "hello", "protocol": self.protocol.VERSION, "pid": os.getpid(),
                   "python": platform.python_version()})
        threading.Thread(target=self.listen, daemon=True).start()
        while True:
            self.answer(*self.requests.get())

    def answer(self, message, arrays):
        from orangecontrib.orange_gualbe_fund.core.cancel import Cancelled
        from orangecontrib.orange_gualbe_fund.i18n import LocalizedError
        ctx = (FitContext if message["op"] == "fit" else Context)(self, message)
        start = time.perf_counter()
        self.loading = 0.
        try:
            ctx.check()
            work = getattr(self, "do_" + message["op"])
            data, out, device = work(message["params"], arrays, ctx)
            reply = {"type": "result", "id": ctx.id, "data": data, "device": device,
                     "seconds": time.perf_counter() - start, "loading": self.loading,
                     "warnings": ctx.warnings}
            self.send(reply, out)
        except Cancelled:
            self.send({"type": "cancelled", "id": ctx.id})
        except LocalizedError as e:
            self.send({"type": "error", "id": ctx.id, "key": e.message.key,
                       "fmt": [_plain(v) for v in e.message.fmt]})
        except Exception as e:  # pylint: disable=broad-except
            traceback.print_exc()
            text = " ".join(str(e).split())[:500]
            self.send({"type": "error", "id": ctx.id, "key": None,
                       "cause": "%s: %s" % (type(e).__name__, text) if text
                       else type(e).__name__})
        finally:
            self.cancelled.discard(ctx.id)
            self.tidy()

    # -- GPU -----------------------------------------------------------------------------

    @property
    def torch(self):
        """PyTorch, con el límite de memoria de la GPU ya puesto."""
        if self._torch is None:
            import torch
            limit = self.config.get("gpu_memory_gb")
            if torch.cuda.is_available():
                total = torch.cuda.get_device_properties(0).total_memory
                torch.cuda.set_per_process_memory_fraction(_share(limit, total))
            elif torch.backends.mps.is_available():
                total = torch.mps.recommended_max_memory()
                torch.mps.set_per_process_memory_fraction(_share(limit, total))
            self._torch = torch
        return self._torch

    @property
    def gpu(self):
        torch = self.torch
        return "cuda" if torch.cuda.is_available() else \
            "mps" if torch.backends.mps.is_available() else None

    def tidy(self):
        """PyTorch se queda con la memoria que ya no usa: se devuelve tras cada petición."""
        if self._torch is not None and self.gpu:
            getattr(self._torch, self.gpu).empty_cache()

    # -- modelos -------------------------------------------------------------------------

    def model(self, adapter, spec, part, device, ctx):
        """El modelo cargado, de la memoria o del disco."""
        key, start = (spec["id"], part, device), time.perf_counter()
        if key not in self.models:
            # comparar varios modelos por particiones no debe cargarlos en cada una
            size = sum(os.path.getsize(f["path"]) for group in ("files", "delta")
                       for n, f in (spec[group] or {}).items()
                       if group == "delta" or adapter.needs(part, n, spec["files"]))
            budget = SHARE * _total_ram()
            while self.models and (len(self.models) >= KEEP or size + sum(
                    self.sizes[k] for k in self.models) > budget):
                self.sizes.pop(self.models.popitem(last=False)[0])
                self.tidy()
            ctx.progress("Loading the model…", 0, 1)
            folder = tempfile.mkdtemp(dir=self.config["tmp"])
            try:
                delta = None
                self._gather({n: f for n, f in spec["files"].items()
                              if adapter.needs(part, n, spec["files"])},
                             os.path.join(folder, "model"), ctx)
                if spec["delta"]:
                    delta = os.path.join(folder, "delta")
                    self._gather(spec["delta"], delta, ctx)
                self.models[key] = adapter.load(
                    os.path.join(folder, "model"), delta, spec["options"], part, device, ctx)
                self.sizes[key] = size
            finally:
                shutil.rmtree(folder, ignore_errors=True)
            ctx.progress("Loading the model…", 1, 1)
            self.loading += time.perf_counter() - start
        self.models.move_to_end(key)
        return self.models[key]

    @staticmethod
    def _gather(files, folder, ctx):
        """Pone los ficheros con su nombre en una carpeta, tras comprobar su huella."""
        from orangecontrib.orange_gualbe_fund.core.adapters.base import ModelError
        for name, f in files.items():
            digest = hashlib.sha256()
            with open(f["path"], "rb") as source:
                for block in iter(lambda: source.read(1 << 22), b""):
                    ctx.check()
                    digest.update(block)
            if digest.hexdigest() != f["sha256"]:
                raise ModelError("The file {} of the model is damaged. Download it again.", name)
            target = os.path.join(folder, *name.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            for link in (os.link, os.symlink, shutil.copyfile):
                try:
                    link(f["path"], target)
                    break
                except OSError:
                    if link is shutil.copyfile:
                        raise

    def _use(self, what, params, arrays, ctx):
        from orangecontrib.orange_gualbe_fund.core import adapters
        spec, wanted = params.pop("model"), params.pop("device", "auto")
        adapter = adapters.get(spec["adapter"])
        part, gpu = adapter.part(params), self.gpu
        if wanted == "gpu" and gpu is None:
            raise adapters.ModelError("This computer has no GPU that the engine can use.")
        able = gpu is not None and adapter.can_use(gpu, spec["options"])
        if wanted == "gpu" and not able:
            raise adapters.ModelError("This model does not work on the graphics card of this "
                                      "computer: choose where to run it again.")
        device = "cpu"
        if able and (wanted == "gpu" or (
                wanted == "auto" and adapter.wants_gpu(gpu, spec["options"], params, arrays))):
            device = gpu

        def go(device):
            net = self.model(adapter, spec, part, device, ctx)
            with ctx.watch(net.module):
                return getattr(adapter, what)(net, dict(params), arrays, ctx)
        try:
            data, out = go(device)
        except Exception as e:  # pylint: disable=broad-except
            if device == "cpu" or not _gpu_failure(e):
                raise
            if wanted == "gpu":
                if "out of memory" in str(e).lower():
                    raise adapters.ModelError("The GPU has run out of memory: use the "
                                              "processor, or less data at once.") from e
                raise
            traceback.print_exc()
            data = None                  # fuera del except, que retiene los tensores del error
        if data is None:
            self.models.pop((spec["id"], part, device), None)
            self.sizes.pop((spec["id"], part, device), None)
            self.tidy()
            ctx.warn("The GPU could not do it, so the processor was used.")
            device = "cpu"
            data, out = go(device)
        return data, out, device

    # -- peticiones ----------------------------------------------------------------------

    def do_predict(self, params, arrays, ctx):
        return self._use("predict", params, arrays, ctx)

    def do_embed(self, params, arrays, ctx):
        return self._use("embed", params, arrays, ctx)

    def do_thumbnails(self, params, arrays, ctx):
        """Las imágenes reducidas a ``size`` × ``size``, sin ningún modelo ni PyTorch."""
        from orangecontrib.orange_gualbe_fund.core.adapters.image import thumbnails
        failures, pixels = thumbnails(params["paths"], params["size"], ctx)
        return {"failures": failures}, {"pixels": pixels}, None

    def do_obtain(self, params, arrays, ctx):
        """Consigue los pesos de un modelo con la biblioteca de sus autores."""
        from orangecontrib.orange_gualbe_fund.core import adapters
        return adapters.get(params["adapter"]).obtain(params, ctx), {}, None

    def do_unload(self, params, arrays, ctx):
        self.models.clear()
        self.sizes.clear()
        return {}, {}, None

    def do_status(self, params, arrays, ctx):
        """Memoria en uso y modelos cargados. No carga PyTorch si no hacía falta."""
        return {"models": [list(k) for k in self.models], "gpu_bytes": self.gpu_bytes(),
                "ram_bytes": _ram()}, {}, None

    def gpu_bytes(self):
        if self._torch is None or not self.gpu:
            return 0
        m = self._torch.mps if self.gpu == "mps" else self._torch.cuda
        return m.driver_allocated_memory() if self.gpu == "mps" else m.memory_reserved()

    # -- entrenar ------------------------------------------------------------------------

    def do_fit(self, params, arrays, ctx):
        """Entrena, o sigue un entrenamiento. Los ficheros de la versión quedan en ``out``."""
        from orangecontrib.orange_gualbe_fund.core import adapters, training
        from orangecontrib.orange_gualbe_fund.core.files import BusyError, FileLock
        folder = params["folder"]
        lock, note = FileLock(os.path.join(folder, "lock")), os.path.join(folder, "job.json")
        try:
            with lock.held(timeout=3):
                if not os.path.isfile(note):          # otra ventana lo ha acabado mientras tanto
                    raise adapters.ModelError("This training has just finished in another window: "
                                              "start it again to see its result.")
                with open(os.path.join(folder, "who"), "w", encoding="utf-8") as f:
                    f.write(params.get("who") or "")
                return self._fit(params, arrays, ctx, adapters, training)
        except BusyError as e:
            raise adapters.ModelError("This training is already running in another window.") from e

    def _fit(self, params, arrays, ctx, adapters, training):
        folder, wanted = params["folder"], params.get("device", "auto")
        adapter, gpu = adapters.get(params["adapter"]), self.gpu
        points, note = training.Points(folder), os.path.join(folder, "device")
        able = gpu is not None and adapter.can_use(gpu, params["options"])
        if wanted == "gpu" and not able:
            raise adapters.ModelError("This computer has no GPU that the engine can use."
                                      if gpu is None else
                                      "This model does not work on the graphics card of this "
                                      "computer: choose where to run it again.")
        device = gpu if able and wanted != "cpu" else "cpu"
        if points.names():                 # se sigue donde se empezó: en otro sitio no sale igual
            with open(note, encoding="utf-8") as f:
                device = f.read().strip()
            if device not in ("cpu", gpu):
                raise adapters.ModelError("This training was started on a graphics card that is "
                                          "not available now.")
        while True:
            with open(note, "w", encoding="utf-8") as f:
                f.write(device)
            try:
                return self._train(params, arrays, ctx, adapter, training, points, device)
            except Exception as e:  # pylint: disable=broad-except
                if device == "cpu" or not _gpu_failure(e):
                    raise
                if "out of memory" in str(e).lower():
                    raise adapters.ModelError(
                        "The training does not fit in the memory of the graphics card set aside for "
                        "it. Use less data at each step, or a smaller model.") from e
                if wanted == "gpu" or points.names():
                    raise
                traceback.print_exc()
            self.tidy()
            ctx.training = False
            ctx.warn("The GPU could not do it, so the processor was used.")
            device = "cpu"

    def _train(self, params, arrays, ctx, adapter, training, points, device):
        import importlib.metadata
        from orangecontrib.orange_gualbe_fund.core.adapters import PACKAGES
        torch, recipe, problem = self.torch, params["recipe"], None
        part, folder = adapter.part(params), tempfile.mkdtemp(dir=self.config["tmp"])
        if device == "cpu":                       # que quede sitio para lo demás
            torch.set_num_threads(max(1, (os.cpu_count() or 2) * 2 // 3))
        try:
            ctx.progress("Loading the model…", 0, 1)
            delta, spec = None, params["model"]
            if spec is None:
                torch.manual_seed(recipe["seed"])
                net = adapter.create(params["config"], part, device)
            else:
                self._gather({n: f for n, f in spec["files"].items()
                              if adapter.needs(part, n, spec["files"])},
                             os.path.join(folder, "model"), ctx)
                if spec["delta"]:
                    delta = os.path.join(folder, "delta")
                    self._gather(spec["delta"], delta, ctx)
                net = adapter.load(os.path.join(folder, "model"), None, spec["options"], part,
                                   device, ctx)
            torch.manual_seed(recipe["seed"])     # LoRA empieza con números al azar
            problem, save = adapter.fit(net, delta, recipe, params, arrays, ctx)
            ctx.training, ctx.problem = True, problem
            found = training.run(problem, recipe, points, ctx, params.get("finish", False))
            out = os.path.join(params["folder"], "out")
            shutil.rmtree(out, ignore_errors=True)
            os.makedirs(out)
            problem.training(False)
            save(out)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
            makers = getattr(problem, "makers", None)
            if makers is not None:
                makers.close()
        return {"history": found.history, "best": found.best, "step": found.step,
                "why": found.why, "seconds": found.seconds, "gpu_bytes": ctx.gpu,
                "learning": sum(p.numel() for p in problem.params.values()),
                "libraries": {n: importlib.metadata.version(n) for n in PACKAGES},
                "files": sorted(os.listdir(out))}, {}, device

    def do_convert(self, params, arrays, ctx):
        from orangecontrib.orange_gualbe_fund.core import adapters
        return {"files": adapters.convert(params["kind"], params["path"], params["folder"],
                                          params["name"])}, {}, None

    def do_probe(self, params, arrays, ctx):
        """Carga las bibliotecas y calcula algo: así se sabe que el motor funciona."""
        import importlib
        import importlib.metadata
        from orangecontrib.orange_gualbe_fund.core import adapters
        names = adapters.LIBRARIES if params["part"] == "base" else (params["part"],)
        for name in names:
            ctx.check()
            importlib.import_module(name)
        torch = self.torch
        devices = ["cpu"] + ([self.gpu] if self.gpu else [])
        for d in devices:
            x = torch.arange(6., device=d).reshape(2, 3)
            if (x @ x.T).sum().item() != 83:
                raise ArithmeticError("wrong result in " + d)
        return {"devices": devices, "versions": {
            n: importlib.metadata.version(n) for n in adapters.PACKAGES
            if params["part"] == "base"}}, {}, None

    def do_sleep(self, params, arrays, ctx):
        """Para las pruebas: ocupa el proceso, atendiendo o no a la orden de parar."""
        end = time.monotonic() + params["seconds"]
        while time.monotonic() < end:
            if params.get("obedient", True):
                ctx.check()
            time.sleep(.01)
        return {}, arrays, None


def _plain(value):
    """Un argumento de un mensaje, que puede ser otro mensaje."""
    from orangecontrib.orange_gualbe_fund.i18n import LocalizedMessage
    if isinstance(value, LocalizedMessage):
        return {"key": value.key, "fmt": [_plain(v) for v in value.fmt]}
    return str(value)


def _total_ram():
    try:
        import psutil
        return psutil.virtual_memory().total
    except Exception:  # pylint: disable=broad-except
        return 8 << 30


def _share(limit_gb, total):
    return max(.02, min(1., limit_gb * 2 ** 30 / total)) if limit_gb else GPU_SHARE


def _gpu_failure(e):
    text = str(e)
    return any(t in text for t in ("MPS", "mps", "CUDA", "cuda")) \
        or "out of memory" in text.lower()


def _ram():
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except Exception:  # pylint: disable=broad-except
        return 0


def main():
    config = json.loads(sys.argv[1])
    inp = os.fdopen(os.dup(0), "rb", buffering=1 << 20)
    out = os.fdopen(os.dup(1), "wb", buffering=1 << 20)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.dup2(2, 1)                 # un print de una biblioteca no puede romper los mensajes
    _bootstrap(config)
    if config.get("gentle") and hasattr(os, "nice"):
        os.nice(10)
    if not config.get("network"):
        sys.addaudithook(_no_network)
    Server(config, inp, out).run()


if __name__ == "__main__":
    main()
elif __name__ == "__mp_main__":          # un ayudante de los que preparan tablas sintéticas
    _bootstrap({"paths": []})
    sys.addaudithook(_no_network)
