"""
2D square-lattice transverse-field Ising model.

    H = -J Σ_<ij> σᶻᵢ σᶻⱼ  -  h Σᵢ σˣᵢ      on an L×L lattice, periodic in both directions

The RBM, Gibbs sampler and SR optimiser are geometry-agnostic, so only the
diagonal (ZZ) part of the local energy changes. The transverse-field part
reuses RBM.local_energy_batch unchanged (called with J = 0).

The exact reference is a matrix-free Lanczos diagonalisation, feasible up to
L = 5 (2^25 ≈ 33.5 million states, about 4 GB of RAM).
"""

import numpy as np
import mlx.core as mx
from scipy.sparse.linalg import LinearOperator, eigsh

from rbm import RBM


class RBM2D(RBM):
    """RBM wavefunction on an L×L periodic lattice (N = L²)."""

    def __init__(self, L: int, alpha: float = 2, seed: int = 0):
        super().__init__(N=L * L, alpha=alpha, seed=seed)
        self.L = L

    def local_energy_batch(self, configs: mx.array, h: float, J: float) -> mx.array:
        Ns = configs.shape[0]
        c = configs.reshape(Ns, self.L, self.L)
        zz = (
            mx.sum(c * mx.roll(c, -1, axis=1), axis=(1, 2))   # vertical bonds
            + mx.sum(c * mx.roll(c, -1, axis=2), axis=(1, 2))  # horizontal bonds
        )
        # transverse-field term from the 1D implementation (geometry-free)
        return super().local_energy_batch(configs, h, 0.0) - J * zz


def ed_exact_energy(L: int, h: float, J: float, ncv: int = 8) -> float:
    """Exact ground-state energy per site by matrix-free Lanczos."""
    N = L * L
    dim = 1 << N
    states = np.arange(dim, dtype=np.int32 if N < 31 else np.int64)

    diag = np.zeros(dim)
    for x in range(L):
        for y in range(L):
            i = x * L + y
            for j in (x * L + (y + 1) % L, ((x + 1) % L) * L + y):
                diag -= J * (2.0 * ((states >> i) & 1) - 1) * (2.0 * ((states >> j) & 1) - 1)

    def matvec(v):
        out = diag * v
        for k in range(N):
            out -= h * v[states ^ (1 << k)]
        return out

    H = LinearOperator((dim, dim), matvec=matvec, dtype=np.float64)
    E0 = eigsh(H, k=1, which="SA", ncv=ncv, tol=1e-8, return_eigenvectors=False)[0]
    return float(E0) / N
