"""In-place CPU inference for cold expert records, with a NumPy reference."""

import ctypes as ct
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from runtime_cuda.inkling.formats import hadamard_factors_np


class ColdJob(NamedTuple):
    base: torch.Tensor
    res: torch.Tensor | None
    weight: float
    gate_cap: float
    up_cap: float


class _Job(ct.Structure):
    _fields_ = [
        ("base", ct.c_void_p),
        ("res", ct.c_void_p),
        ("weight", ct.c_float),
        ("gate_cap", ct.c_float),
        ("up_cap", ct.c_float),
    ]


@lru_cache(maxsize=1)
def _compile():
    compiler = os.getenv("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not compiler or not shutil.which(compiler):
        return None
    src = Path(__file__).with_name("cpu_experts_kernel.cpp")
    flags = [
        "-std=c++17",
        "-O3",
        "-march=native",
        "-ffast-math",
        "-funroll-loops",
        "-shared",
        "-fPIC",
        "-fopenmp",
    ]
    if sys.platform == "darwin" and "Apple clang" in subprocess.check_output(
        [compiler, "--version"], text=True
    ):
        # PyTorch ships LLVM's OpenMP runtime on macOS. Use that same copy.
        lib = Path(torch.__file__).parent / "lib"
        flags[-1:] = [
            "-Xpreprocessor",
            "-fopenmp",
            f"-L{lib}",
            f"-Wl,-rpath,{lib}",
            "-lomp",
        ]
    identity = repr(
        (compiler, flags, platform.machine(), platform.processor())
    ).encode()
    name = hashlib.sha256(src.read_bytes() + identity).hexdigest()[:20]
    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "lamq_stacked"
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / f"experts_{name}.so"
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            target = Path(tmp) / path.name
            subprocess.run([compiler, str(src), *flags, "-o", str(target)], check=True)
            target.replace(path)
    forward = ct.CDLL(str(path)).stacked_cpu_experts_forward
    forward.argtypes = [ct.c_void_p] * 6 + [ct.c_int] + [ct.c_void_p] * 4 + [ct.c_int]
    forward.restype = None
    return forward


def _float(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    return np.ascontiguousarray(x, dtype=np.float32)


class CPUExperts:
    def __init__(
        self,
        dn_base_signs,
        dn_res_signs,
        lut_rtr0p5,
        lut_rtr2,
        offsets,
        *,
        hidden=2304,
        threads=None,
        native=True,
    ):
        self.h = hidden
        self.signs = np.stack([_float(dn_base_signs), _float(dn_res_signs)])
        self.d = self.signs.shape[1]
        self.a, self.b = map(_float, hadamard_factors_np(self.d))
        self.base = _float(lut_rtr0p5).reshape(1024, 2)
        r = _float(lut_rtr2)
        if r.size == 32768:
            r = r.reshape(-1, 2)[:4096, 1]
        self.res = np.ascontiguousarray(r.reshape(4096))
        self.offsets = np.array([offsets["gu"], offsets["dn"]], dtype=np.int32)
        self.lengths = []
        for kind, div in enumerate((16, 4)):
            end = 0
            for off, m, n in zip(self.offsets, (2 * self.d, self.h), (self.h, self.d)):
                c, s = map(int, off[2 * kind : 2 * kind + 2])
                if c < end or s < c + m * n // div or c % 4 or s % 2:
                    raise ValueError("invalid CPU expert offsets")
                end = s + m * 2
            self.lengths.append(end)
        self.threads = int(
            threads or os.getenv("OMP_NUM_THREADS", min(8, os.cpu_count() or 1))
        )
        if (
            self.threads < 1
            or self.signs.shape != (2, self.d)
            or hidden % 64
            or self.d % 64
        ):
            raise ValueError("invalid CPU expert configuration")
        self.forward = (
            _compile() if native and (hidden, self.d) == (2304, 1152) else None
        )

    def __call__(self, x_base_rot, x_res_rot, jobs, *, out=None):
        xb, xr = (_float(x).reshape(self.h) for x in (x_base_rot, x_res_rot))
        if out is None:
            out = torch.empty(self.h, dtype=torch.float32)
        if (
            out.is_cuda
            or out.dtype != torch.float32
            or out.shape != (self.h,)
            or not out.is_contiguous()
        ):
            raise ValueError("expected a contiguous CPU float32 output")
        for job in jobs:
            for i, record in enumerate(job[:2]):
                if i and record is None:
                    continue
                if (
                    record.device.type != "cpu"
                    or not record.is_contiguous()
                    or record.nbytes < self.lengths[i]
                ):
                    raise ValueError("invalid or truncated host record")
        if self.forward is None or not jobs:
            out.numpy()[:] = self._numpy(xb, xr, jobs)
        else:
            batch = (_Job * len(jobs))(
                *(
                    _Job(
                        j.base.data_ptr(),
                        j.res.data_ptr() if j.res is not None else None,
                        j.weight,
                        j.gate_cap,
                        j.up_cap,
                    )
                    for j in jobs
                )
            )
            self.forward(
                xb.ctypes.data,
                xr.ctypes.data,
                self.signs[0].ctypes.data,
                self.signs[1].ctypes.data,
                self.b.ctypes.data,
                batch,
                len(jobs),
                self.offsets.ctypes.data,
                self.base.ctypes.data,
                self.res.ctypes.data,
                out.data_ptr(),
                self.threads,
            )
        return out

    def _numpy(self, xb, xr, jobs):
        def project(records, inputs, m, n, offsets):
            y = np.zeros(m, np.float32)
            for i, record in enumerate(records):
                if record is None:
                    continue
                c, s = offsets[2 * i : 2 * i + 2]
                step, mask, table = (2, 4095, self.res) if i else (1, 1023, self.base)
                cols = n if i else n // 2
                words = cols * step // 32
                buf = record.numpy()
                codes = np.ndarray((m, words), "<u4", buf, c)
                scales = np.ndarray((m,), "<f2", buf, s)
                bit = np.arange(cols - 1, -1, -1, dtype=np.uint64) * step
                w, shift = bit >> 5, bit & 31
                for r in range(0, m, 256):
                    sl = slice(r, r + 256)
                    a = np.pad(codes[sl].astype(np.uint64), ((0, 0), (0, 1)))
                    indices = ((a[:, w] | (a[:, w + 1] << 32)) >> shift) & mask
                    y[sl] += (table[indices].reshape(-1, n) @ inputs[i]) * scales[sl]
            return y

        result = np.zeros(self.h, np.float32)
        for j in jobs:
            g, u = np.split(
                project(j[:2], (xb, xr), 2 * self.d, self.h, self.offsets[0]), 2
            )
            v = np.tanh(g / j.gate_cap) * j.gate_cap / (1 + np.exp(-g))
            v *= np.tanh(u / j.up_cap) * j.up_cap
            z = (
                self.a
                @ (self.signs * v).reshape(2, len(self.a), len(self.b))
                @ self.b.T
            )
            rot = z.reshape(2, -1) * (self.d**-0.5)
            result += j.weight * project(j[:2], rot, self.h, self.d, self.offsets[1])
        return result
