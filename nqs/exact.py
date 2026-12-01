"""
Exact reference results.

  * ``jw_exact_energy``  — 1D periodic TFIM ground-state energy (Jordan-Wigner)
  * ``build_sparse``     — sparse H in the full 2^N basis from any Hamiltonian
  * ``ground_state``     — Lanczos (scipy eigsh) ground state, N <~ 22
  * ``all_configs``      — every spin configuration, in basis order
"""
from __future__ import annotations

import math

import numpy as np

from .backend import Backend

_NP = None


def _np_backend() -> Backend:
    global _NP
    if _NP is None:
        _NP = Backend("numpy", dtype="float64")
    return _NP


def jw_exact_energy(N: int, h: float, J: float) -> float:
    """
    Ground-state energy of H = -J sum s^z s^z - h sum s^x on a periodic chain.

    For even N the ground state lies in the even-parity sector, where the
    fermions obey antiperiodic boundary conditions: k = 2 pi (n + 1/2) / N.
    """
    k = 2 * np.pi * (np.arange(N) + 0.5) / N
    eps = 2.0 * np.sqrt(h ** 2 + J ** 2 + 2 * h * J * np.cos(k))
    return float(-0.5 * eps.sum())


def all_configs(N: int, start: int = 0, stop: int = None) -> np.ndarray:
    """Configurations idx in [start, stop) as +-1 floats; bit i = 0 -> s_i = +1."""
    stop = 2 ** N if stop is None else stop
    idx = np.arange(start, stop, dtype=np.int64)
    bits = (idx[:, None] >> np.arange(N)) & 1
    return (1 - 2 * bits).astype(np.float64)


def config_index(s: np.ndarray) -> np.ndarray:
    """Inverse of all_configs: (Ns, N) +-1 -> basis index."""
    bits = (np.asarray(s) < 0).astype(np.int64)
    return (bits << np.arange(bits.shape[1])).sum(axis=1)


def build_sparse(H, max_sites: int = 22, chunk: int = 1 << 15):
    import scipy.sparse as sp

    N = H.N
    if N > max_sites:
        raise ValueError(f"N={N} too large for exact diagonalisation (max {max_sites})")
    be = _np_backend()
    dim = 2 ** N
    rows, cols, vals = [], [], []
    masks = [(1 << t.flips).sum(axis=1) for t in H.terms]
    for start in range(0, dim, chunk):
        stop = min(dim, start + chunk)
        idx = np.arange(start, stop, dtype=np.int64)
        s = all_configs(N, start, stop)
        rows.append(idx)
        cols.append(idx)
        vals.append(H.diagonal(be, s))
        for t, m in zip(H.terms, masks):
            el = H.offdiag(be, s, t)                     # (n, C)
            j = idx[:, None] ^ m[None, :]
            nz = el != 0
            rows.append(np.broadcast_to(idx[:, None], el.shape)[nz])
            cols.append(j[nz])
            vals.append(el[nz])
    M = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(dim, dim),
    ).tocsr()
    M.sum_duplicates()
    return M


def ground_state(H, max_sites: int = 22):
    """Return (E0, psi0) with psi0 real and normalised (phase fixed to max>0)."""
    from scipy.sparse.linalg import eigsh

    M = H.to_sparse(max_sites=max_sites)
    if M.shape[0] <= 64:
        w, v = np.linalg.eigh(M.toarray())
        E0, psi = w[0], v[:, 0]
    else:
        w, v = eigsh(M, k=1, which="SA", tol=1e-10)
        E0, psi = w[0], v[:, 0]
    psi = psi * np.sign(psi[np.argmax(np.abs(psi))])
    return float(E0), psi


def tfim_1d_critical_e_inf() -> float:
    """Thermodynamic-limit E/N of the 1D TFIM at h = J = 1:  -4/pi."""
    return -4.0 / math.pi
