r"""
Observables estimated from Monte Carlo samples of |Psi|^2.

Diagonal ones (functions of s^z) are plain sample means.  ``sigma_x`` is
off-diagonal and uses the RBM amplitude ratio  <s^x_i> = <Psi(s^i)/Psi(s)>.

Note: for a Heisenberg model solved with the Marshall rotation, s^z
quantities are unaffected, but s^x / s^y on sublattice B pick up a sign.

V-score (Wu et al., Science 2024):  V = N Var(E) / (E - E_inf)^2 with
E_inf = 0 here; a scale-free accuracy measure (smaller is better, 0 for an
eigenstate).
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

from .vmc import local_energy


def _mean_err(x: np.ndarray):
    return float(x.mean()), float(x.std() / math.sqrt(len(x)))


def measure(H, model, sampler, n_samples: int = 4000, lattice=None) -> Dict[str, tuple]:
    """Return {name: (mean, std_error)} for a standard set of observables."""
    be, xp = model.be, model.be.xp
    s = sampler.sample(n_samples)
    N = model.N
    E = be.to_numpy(xp.real(local_energy(H, model, s)))
    sn = be.to_numpy(s)
    out = {}
    out["energy_per_site"] = _mean_err(E / N)
    var = E.var()
    out["energy_variance"] = (float(var), float("nan"))
    out["v_score"] = (float(N * var / E.mean() ** 2), float("nan"))

    mz = sn.mean(axis=1)
    out["mz"] = _mean_err(mz)
    out["abs_mz"] = _mean_err(np.abs(mz))
    out["mz2"] = _mean_err(mz ** 2)

    if lattice is not None and getattr(lattice, "sublattice", None) is not None:
        sign = 1 - 2 * lattice.sublattice
        ms = (sn * sign).mean(axis=1)
        out["staggered_m2"] = _mean_err(ms ** 2)

    if lattice is not None and len(lattice.bonds):
        b = lattice.bonds
        out["nn_zz"] = _mean_err((sn[:, b[:, 0]] * sn[:, b[:, 1]]).mean(axis=1))

    # <s^x> via amplitude ratios (average over sites)
    flips = be.asarray(np.arange(N)[:, None])
    ratio = xp.exp(model.log_ratio_flips(s, flips))
    out["sx"] = _mean_err(be.to_numpy(xp.real(ratio)).mean(axis=1))
    return out


def zz_correlation(sn: np.ndarray, lattice) -> np.ndarray:
    """
    Translation-averaged <s^z_0 s^z_r> as a function of the displacement
    vector, returned with the lattice shape (hypercubic lattices).
    """
    shape = lattice.shape
    grid = sn.reshape(sn.shape[0], *shape)
    axes = tuple(range(1, grid.ndim))
    f = np.fft.fftn(grid, axes=axes)
    corr = np.fft.ifftn(f * np.conj(f), axes=axes).real / sn.shape[1]
    return corr.mean(axis=0)


def structure_factor(sn: np.ndarray, lattice) -> np.ndarray:
    """S(q) = (1/N) |sum_i e^{iqr_i} s_i|^2 averaged over samples."""
    shape = lattice.shape
    grid = sn.reshape(sn.shape[0], *shape)
    axes = tuple(range(1, grid.ndim))
    f = np.fft.fftn(grid, axes=axes)
    return (np.abs(f) ** 2).mean(axis=0) / sn.shape[1]
