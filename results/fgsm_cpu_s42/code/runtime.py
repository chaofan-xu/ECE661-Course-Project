"""Single-device backends; accelerator packages are loaded only on request."""

import importlib.metadata
import os
import platform
import random
import sys

import numpy as np
import torch


class Runtime:
    def __init__(self, backend, seed):
        self.backend = backend
        self.xm = None
        self.xla_mat_mul_precision = None
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if backend != "cpu":
            for key in ("XLA_USE_BF16", "XLA_DOWNCAST_BF16"):
                if os.environ.get(key, "0").lower() not in {"0", "false", ""}:
                    raise RuntimeError(f"Unset {key}: the shared protocol requires float32")
        if backend == "cpu":
            self.device = torch.device("cpu")
        elif backend == "torchtpu":
            import torch_tpu  # noqa: F401 -- registers the native TPU backend
            if not torch.accelerator.is_available() or torch.accelerator.device_count() != 1:
                raise RuntimeError("This pipeline requires one visible TPU device (v6e-1)")
            self.device = torch.device("tpu:0")
            torch.tpu.manual_seed_all(seed)
        elif backend == "xla":
            os.environ.setdefault("PJRT_DEVICE", "TPU")
            import torch_xla
            import torch_xla.core.xla_model as xm
            import torch_xla.runtime as xr
            from torch_xla import backends
            if xr.device_type() != "TPU" or xr.global_runtime_device_count() != 1:
                raise RuntimeError("XLA backend requires one TPU runtime device")
            # TPU convolution and matmul can use BF16 even with FP32 tensors.
            if backends.get_mat_mul_precision() != "highest":
                backends.set_mat_mul_precision("highest")
            self.xla_mat_mul_precision = backends.get_mat_mul_precision()
            self.xla = torch_xla
            self.xm = xm
            self.device = torch_xla.device()
            xm.set_rng_state(seed, self.device)
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def step(self, optimizer):
        if self.xm is None:
            optimizer.step()
        else:
            self.xm.optimizer_step(optimizer)
        self.sync()

    def sync(self):
        if self.backend == "torchtpu":
            torch.accelerator.synchronize()
        elif self.backend == "xla":
            self.xla.sync(wait=True)

    def rng_state(self):
        state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
        if self.backend == "torchtpu":
            state["device"] = torch.tpu.get_rng_state()
        elif self.backend == "xla":
            state["device"] = self.xm.get_rng_state(self.device)
        return state

    def restore_rng(self, state):
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if self.backend == "torchtpu":
            torch.tpu.set_rng_state(state["device"])
        elif self.backend == "xla":
            self.xm.set_rng_state(state["device"], self.device)


def environment_info():
    versions = {}
    for name in ("torch", "torchvision", "torch-tpu", "torch-xla", "libtpu", "numpy", "ece661-regularization"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    # No environment dump: credentials may be present in the shell.
    return {"python": sys.version, "platform": platform.platform(), "packages": versions}
