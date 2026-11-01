"""
Array-backend abstraction.

The solver is written against a small common subset of the NumPy API so that
the same code runs on

  * ``numpy``  — CPU, float64 by default (reference / debugging)
  * ``cupy``   — NVIDIA GPUs (CUDA), float32 by default
  * ``mlx``    — Apple Silicon (Metal) or MLX-CPU, float32 by default

Everything that differs between the three libraries (random numbers, dense
linear solves, host transfer, lazy evaluation) goes through a ``Backend``
instance.  Everything else uses ``be.xp`` directly, e.g. ``be.xp.exp``.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

_AVAILABLE = ("numpy", "cupy", "mlx")


class Backend:
    """
    Parameters
    ----------
    name   : "numpy" | "cupy" | "mlx" | "auto"
             "auto" picks cupy if a CUDA device is visible, then mlx on Apple
             Silicon, then numpy.
    dtype  : "float32" | "float64" | None (backend default)
    seed   : RNG seed
    """

    def __init__(self, name: str = "auto", dtype: Optional[str] = None, seed: int = 0):
        if name == "auto":
            name = _auto_name()
        if name not in _AVAILABLE:
            raise ValueError(f"unknown backend {name!r}; choose from {_AVAILABLE}")
        self.name = name

        if name == "numpy":
            self.xp = np
        elif name == "cupy":
            import cupy as cp  # noqa: WPS433
            self.xp = cp
        else:
            import mlx.core as mx  # noqa: WPS433
            self.xp = mx

        if dtype is None:
            dtype = "float64" if name == "numpy" else "float32"
        if name == "mlx" and dtype == "float64" and self.xp.default_device() != self.xp.cpu:
            raise ValueError("MLX only supports float64 on the CPU device")
        self.real_dtype = getattr(self.xp, dtype)
        self.complex_dtype = getattr(self.xp, "complex128" if dtype == "float64" else "complex64")
        self.seed(seed)

    # ------------------------------------------------------------------ RNG
    def seed(self, seed: int) -> None:
        if self.name == "numpy":
            self._rng = np.random.default_rng(seed)
        elif self.name == "cupy":
            self._rng = self.xp.random.RandomState(seed)
        else:
            self._key = self.xp.random.key(seed)

    def _next_key(self):
        self._key, sub = self.xp.random.split(self._key)
        return sub

    def normal(self, shape, scale: float = 1.0):
        if self.name == "numpy":
            out = self._rng.standard_normal(shape)
        elif self.name == "cupy":
            out = self._rng.standard_normal(shape)
        else:
            out = self.xp.random.normal(shape, key=self._next_key())
        return (out * scale).astype(self.real_dtype)

    def uniform(self, shape):
        if self.name == "numpy":
            out = self._rng.random(shape)
        elif self.name == "cupy":
            out = self._rng.random_sample(shape)
        else:
            out = self.xp.random.uniform(shape=shape, key=self._next_key())
        return out.astype(self.real_dtype)

    def randint(self, low: int, high: int, shape):
        if self.name == "numpy":
            return self._rng.integers(low, high, size=shape)
        if self.name == "cupy":
            return self._rng.randint(low, high, size=shape)
        return self.xp.random.randint(low, high, shape, key=self._next_key())

    # ------------------------------------------------------- conversions
    def asarray(self, x, dtype=None):
        if self.name == "mlx":
            arr = self.xp.array(np.asarray(x)) if not isinstance(x, self.xp.array) else x
        else:
            arr = self.xp.asarray(x)
        return arr.astype(dtype) if dtype is not None else arr

    def to_numpy(self, x) -> np.ndarray:
        if self.name == "cupy":
            return self.xp.asnumpy(x)
        return np.asarray(x)

    def item(self, x):
        v = x.item()
        return v

    def sync(self, *arrays) -> None:
        """Force evaluation (MLX is lazy) / wait for the device (CuPy)."""
        if self.name == "mlx":
            self.xp.eval(*arrays)
        elif self.name == "cupy":
            self.xp.cuda.get_current_stream().synchronize()

    def is_complex(self, x) -> bool:
        if self.name == "mlx":
            return x.dtype == self.xp.complex64
        return self.xp.iscomplexobj(x)

    # ------------------------------------------------------------ math
    def logcosh(self, x):
        """Numerically stable log(cosh(x)) for real or complex x.

        log cosh z = s z + log(1 + exp(-2 s z)) - log 2,  s = sign(Re z)
        so the exponential never overflows.
        """
        xp = self.xp
        s = xp.where(xp.real(x) >= 0, 1.0, -1.0).astype(self.real_dtype)
        sx = s * x
        return sx + xp.log1p(xp.exp(-2.0 * sx)) - math.log(2.0)

    def solve(self, A, b):
        """Dense linear solve A x = b (A Hermitian positive definite)."""
        if self.name == "mlx":
            # MLX linalg is CPU-only and real-only; on unified memory a host
            # round trip is cheap compared with building A.
            x = np.linalg.solve(self.to_numpy(A), self.to_numpy(b))
            return self.asarray(x, dtype=A.dtype)
        return self.xp.linalg.solve(A, b)

    def __repr__(self) -> str:
        return f"Backend({self.name}, {self.real_dtype})"


def _auto_name() -> str:
    try:
        import cupy as cp  # noqa: WPS433
        if cp.cuda.runtime.getDeviceCount() > 0:
            return "cupy"
    except Exception:  # pragma: no cover - depends on machine
        pass
    try:
        import mlx.core as mx  # noqa: WPS433
        if mx.metal.is_available():
            return "mlx"
    except Exception:  # pragma: no cover
        pass
    return "numpy"
