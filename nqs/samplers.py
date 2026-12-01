"""
Monte Carlo samplers for |Psi(s)|^2.

  * ``GibbsSampler``       — block Gibbs over (visible, hidden) units.  Exact
                             for a *real* RBM in the sqrt(F_rbm) convention.
                             Fast mixing, but cannot conserve total S^z.
  * ``MetropolisSampler``  — works for any model with ``propose`` (incl.
                             complex RBMs).  Moves:
                               "flip"      single random spin flip
                               "exchange"  swap a random nearest-neighbour
                                           bond, conserving total S^z
  * ``ExactSampler``       — i.i.d. samples from the exact |Psi|^2 by
                             enumerating all 2^N configurations (tests, N<=20)

All samplers keep ``n_chains`` parallel chains on the backend.  ``sample(n)``
returns an (n, N) array; with n_chains == n each call returns one config per
chain after ``sweeps`` sweeps of decorrelation.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .exact import all_configs


def _random_spins(be, n, N):
    return be.xp.where(be.uniform((n, N)) < 0.5, 1.0, -1.0).astype(be.real_dtype)


def _random_fixed_mag(be, n, N, n_up):
    """n configs with exactly n_up spins up, uniformly at random."""
    keys = be.to_numpy(be.uniform((n, N)))
    order = np.argsort(keys, axis=1)
    s = -np.ones((n, N))
    np.put_along_axis(s, order[:, :n_up], 1.0, axis=1)
    return be.asarray(s, dtype=be.real_dtype)


class _Base:
    def __init__(self, model, n_chains, sweeps, n_burn):
        self.model = model
        self.be = model.be
        self.N = model.N
        self.n_chains = int(n_chains)
        self.sweeps = int(sweeps)
        self.n_burn = int(n_burn)
        self.acceptance = float("nan")
        self._burnt = False

    def reset(self):
        self._burnt = False

    def sample(self, n_samples: int):
        if not self._burnt:
            for _ in range(self.n_burn):
                self._sweep()
            self._burnt = True
        chunks = []
        for _ in range(math.ceil(n_samples / self.n_chains)):
            for _ in range(self.sweeps):
                self._sweep()
            chunks.append(self.s)
        out = chunks[0] if len(chunks) == 1 else self.be.xp.concatenate(chunks, axis=0)
        out = out[:n_samples]
        self.be.sync(out)
        return out


class GibbsSampler(_Base):
    def __init__(self, model, n_chains: int = 1000, sweeps: int = 1, n_burn: int = 50):
        if getattr(model, "is_complex", False):
            raise ValueError("Gibbs sampling needs a real RBM; use MetropolisSampler")
        super().__init__(model, n_chains, sweeps, n_burn)
        self.s = _random_spins(self.be, self.n_chains, self.N)
        self.acceptance = 1.0

    def _sweep(self):
        be, xp = self.be, self.be.xp
        a, b, W = self.model._full_cached()
        theta = self.s @ W + b
        # P(h_j = +1 | s) = 1 / (1 + exp(-2 theta_j))
        p_h = 1.0 / (1.0 + xp.exp(-2.0 * theta))
        h = xp.where(be.uniform(theta.shape) < p_h, 1.0, -1.0).astype(be.real_dtype)
        xi = h @ W.T + a
        p_s = 1.0 / (1.0 + xp.exp(-2.0 * xi))
        self.s = xp.where(be.uniform(xi.shape) < p_s, 1.0, -1.0).astype(be.real_dtype)
        be.sync(self.s)


class MetropolisSampler(_Base):
    """
    Parameters
    ----------
    move       : "flip" or "exchange"
    lattice    : needed for "exchange" (bonds to propose swaps on)
    total_sz   : for "exchange", initial sum_i s_i (default 0 for even N,
                 1 for odd N).  Preserved exactly by the dynamics.
    sweeps     : sweeps between returned samples; one sweep = N proposals
    """

    def __init__(self, model, n_chains: int = 1000, move: str = "flip", lattice=None,
                 total_sz: Optional[int] = None, sweeps: int = 1, n_burn: int = 50):
        super().__init__(model, n_chains, sweeps, n_burn)
        be = self.be
        self.move = move
        if move == "flip":
            self.s = _random_spins(be, self.n_chains, self.N)
        elif move == "exchange":
            if lattice is None:
                raise ValueError("exchange moves need a lattice")
            self.bonds = be.asarray(lattice.bonds)
            self.n_bonds = len(lattice.bonds)
            if total_sz is None:
                total_sz = self.N % 2
            if (self.N + total_sz) % 2:
                raise ValueError("total_sz must have the parity of N")
            self.s = _random_fixed_mag(be, self.n_chains, self.N, (self.N + total_sz) // 2)
        else:
            raise ValueError(f"unknown move {move!r}")
        self.theta = self.model.theta(self.s)
        be.sync(self.s, self.theta)

    def reset(self):
        super().reset()
        self.theta = self.model.theta(self.s)

    def sample(self, n_samples):
        # parameters may have changed since the last call
        self.theta = self.model.theta(self.s)
        return super().sample(n_samples)

    def _sweep(self):
        be, xp = self.be, self.be.xp
        nc = self.n_chains
        acc = 0.0
        for step in range(self.N):
            if self.move == "flip":
                sites = be.randint(0, self.N, (nc, 1))
            else:
                sites = self.bonds[be.randint(0, self.n_bonds, (nc,))]       # (nc, 2)
            dlog, dth = self.model.propose(self.s, self.theta, sites)
            if self.move == "exchange":
                sv = xp.take_along_axis(self.s, sites, axis=1)
                movable = sv[:, 0] != sv[:, 1]          # swapping equal spins is a no-op
            log_acc = 2.0 * xp.real(dlog)
            accept = xp.log(be.uniform((nc,)) + 1e-30) < log_acc
            if self.move == "exchange":
                accept = accept & movable
            # apply accepted flips
            flip = xp.ones((nc, self.N), dtype=be.real_dtype)
            flip = _scatter_neg(be, flip, sites)
            self.s = xp.where(accept[:, None], self.s * flip, self.s)
            self.theta = xp.where(accept[:, None], self.theta + dth, self.theta)
            acc_step = accept.astype(be.real_dtype).mean()
            acc = acc + acc_step
            if be.name == "mlx" and step % 8 == 7:
                be.sync(self.s, self.theta)
        be.sync(self.s, self.theta)
        self.acceptance = be.item(acc) / self.N


def _scatter_neg(be, ones, sites):
    """Return `ones` with -1 written at [n, sites[n, k]] for all k."""
    xp = be.xp
    N = ones.shape[1]
    ar = xp.arange(N)
    hit = (sites[:, :, None] == ar[None, None, :]).any(axis=1)   # (nc, N)
    return xp.where(hit, -ones, ones)


class ExactSampler:
    """i.i.d. sampling from the exact |Psi|^2 (all 2^N configs)."""

    def __init__(self, model, max_sites: int = 20, sector_sz: Optional[int] = None):
        if model.N > max_sites:
            raise ValueError("system too large for exact sampling")
        self.model, self.be, self.N = model, model.be, model.N
        configs = all_configs(self.N)
        if sector_sz is not None:
            configs = configs[configs.sum(axis=1) == sector_sz]
        self.configs_np = configs
        self.configs = self.be.asarray(configs, dtype=self.be.real_dtype)
        self.acceptance = 1.0
        self._rng = np.random.default_rng(1234)

    def reset(self):
        pass

    def probabilities(self) -> np.ndarray:
        lp = self.be.to_numpy(self.be.xp.real(self.model.log_psi(self.configs)))
        w = np.exp(2.0 * (lp - lp.max()))
        return w / w.sum()

    def sample(self, n_samples):
        p = self.probabilities()
        idx = self._rng.choice(len(p), size=n_samples, p=p)
        return self.configs[self.be.asarray(idx)]
