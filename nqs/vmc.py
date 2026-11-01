r"""
Variational Monte Carlo with Stochastic Reconfiguration.

With centred log-derivatives  O_c = O - <O>  (Ns x P) and centred local
energies  E_c = E_loc - <E_loc>,

    S = O_c^H O_c / Ns          (quantum geometric tensor)
    F = O_c^H E_c / Ns          (energy force; dE/dp* = F)
    p <- p - lr (S + eps 1)^{-1} F

Note on the learning rate: the original main.py used g = 2F, so its
``eta`` corresponds to ``lr = 2 * eta`` here.

Solvers for (S + eps) x = F
  "dense"   build S (P x P) and solve:            O(Ns P^2 + P^3)
  "minsr"   push-through identity, solve in sample space
            x = O_c^H (O_c O_c^H / Ns + eps)^{-1} E_c / Ns:   O(Ns^2 P + Ns^3)
            exact, and much cheaper when Ns < P
  "cg"      matrix-free conjugate gradient (never forms S)
  "auto"    minsr if Ns < P, else dense if P <= 6000, else cg
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np


@dataclass
class StepStats:
    step: int
    energy: float           # <H> / N
    error: float            # naive standard error of <H>/N
    variance: float         # Var(E_loc) / N^2
    acceptance: float
    time: float

    @property
    def as_dict(self):
        return self.__dict__.copy()


@dataclass
class History:
    stats: List[StepStats] = field(default_factory=list)

    def append(self, s):
        self.stats.append(s)

    def energies(self) -> np.ndarray:
        return np.array([s.energy for s in self.stats])

    def tail_energy(self, frac: float = 0.2):
        """Mean and std error of the energy over the last ``frac`` of the run."""
        e = self.energies()
        tail = e[-max(1, int(len(e) * frac)):]
        return float(tail.mean()), float(tail.std() / math.sqrt(len(tail)))


def local_energy(H, model, s):
    """E_loc(s) = H_ss + sum_s' H_ss' Psi(s')/Psi(s)    shape (Ns,)."""
    xp = model.be.xp
    theta = model.theta(s)
    E = H.diagonal(model.be, s)
    if model.is_complex:
        E = E.astype(model.dtype)
    for t in H.terms:
        flips = H._dev(model.be, ("flips", id(t)), t.flips)
        el = H.offdiag(model.be, s, t)                         # (Ns, C)
        lr = model.log_ratio_flips(s, flips, theta=theta)
        # Disallowed moves (el == 0) may lead far outside the sampled sector,
        # where the ratio can overflow: zero them before exponentiating.
        nz = el != 0
        ratio = xp.where(nz, xp.exp(xp.where(nz, lr, 0.0)), 0.0)
        E = E + (el * ratio).sum(axis=1)
    return E


class VMC:
    def __init__(self, H, model, sampler, n_samples: int = 1000, lr: float = 0.05,
                 diag_shift: float = 0.01, diag_shift_end: Optional[float] = None,
                 solver: str = "auto", cg_tol: float = 1e-6, cg_maxiter: int = 200,
                 max_update_norm: Optional[float] = 0.5):
        self.H, self.model, self.sampler = H, model, sampler
        self.be = model.be
        self.n_samples = int(n_samples)
        self.lr = lr
        self.eps0 = diag_shift
        self.eps1 = diag_shift if diag_shift_end is None else diag_shift_end
        self.solver = solver
        self.cg_tol, self.cg_maxiter = cg_tol, cg_maxiter
        self.max_update_norm = max_update_norm
        self.history = History()
        self._x0 = None
        self.n_step = 0

    # ------------------------------------------------------------------
    def _pick_solver(self, Ns, P):
        if self.solver != "auto":
            return self.solver
        if Ns < P:
            return "minsr"
        return "dense" if P <= 6000 else "cg"

    def sr_direction(self, Oc, Ec, eps):
        """Solve (S + eps) x = F;  Oc (Ns, P), Ec (Ns,)."""
        be, xp = self.be, self.be.xp
        Ns, P = Oc.shape
        OcH = xp.conj(Oc).T if self.model.is_complex else Oc.T
        method = self._pick_solver(Ns, P)
        if method == "dense":
            S = OcH @ Oc / Ns + eps * xp.eye(P, dtype=Oc.dtype)
            F = OcH @ Ec / Ns
            return be.solve(S, F)
        if method == "minsr":
            T = Oc @ OcH / Ns + eps * xp.eye(Ns, dtype=Oc.dtype)
            y = be.solve(T, Ec / Ns)
            return OcH @ y
        if method == "cg":
            F = OcH @ Ec / Ns
            return self._cg(lambda v: OcH @ (Oc @ v) / Ns + eps * v, F)
        raise ValueError(f"unknown SR solver {method!r}")

    def _cg(self, A, b):
        be, xp = self.be, self.be.xp
        x = self._x0 if self._x0 is not None and self._x0.shape == b.shape else xp.zeros_like(b)
        r = b - A(x)
        p = r
        rs = xp.real((xp.conj(r) * r).sum())
        bnorm = math.sqrt(be.item(xp.real((xp.conj(b) * b).sum()))) + 1e-30
        for _ in range(self.cg_maxiter):
            Ap = A(p)
            alpha = rs / xp.real((xp.conj(p) * Ap).sum())
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = xp.real((xp.conj(r) * r).sum())
            if math.sqrt(be.item(rs_new)) < self.cg_tol * bnorm:
                break
            p = r + (rs_new / rs) * p
            rs = rs_new
        self._x0 = x
        return x

    # ------------------------------------------------------------------
    def step(self, eps: Optional[float] = None) -> StepStats:
        be, xp = self.be, self.be.xp
        t0 = time.time()
        eps = self.eps0 if eps is None else eps
        s = self.sampler.sample(self.n_samples)
        Ns = s.shape[0]
        E = local_energy(self.H, self.model, s)
        O = self.model.log_derivs(s)
        Em = E.mean()
        Ec = E - Em
        Oc = O - O.mean(axis=0)
        be.sync(Ec, Oc)

        delta = self.sr_direction(Oc, Ec, eps)
        if self.max_update_norm is not None:
            nrm = math.sqrt(be.item(xp.real((xp.conj(delta) * delta).sum())))
            if nrm * self.lr > self.max_update_norm:
                delta = delta * (self.max_update_norm / (nrm * self.lr))
        self.model.update(delta, self.lr)

        N = self.model.N
        e_mean = be.item(xp.real(Em)) / N
        var = be.item((xp.abs(Ec) ** 2).mean()) / N ** 2
        self.n_step += 1
        st = StepStats(self.n_step, e_mean, math.sqrt(var / Ns), var,
                       float(self.sampler.acceptance), time.time() - t0)
        if not math.isfinite(e_mean):
            raise FloatingPointError("energy became non-finite; lower lr or raise diag_shift")
        self.history.append(st)
        return st

    def run(self, n_steps: int, log_every: int = 50, exact: Optional[float] = None,
            callback: Optional[Callable[[StepStats], None]] = None) -> History:
        """exact: optional reference E/N, shown as a relative error column."""
        hdr = f"{'step':>6} {'E/N':>12} {'err':>9} {'Var/N^2':>10} {'acc':>5}"
        if exact is not None:
            hdr += f" {'rel.err':>9}"
        if log_every:
            print(hdr)
            print("-" * len(hdr))
        for t in range(n_steps):
            frac = t / max(1, n_steps - 1)
            eps = self.eps0 + (self.eps1 - self.eps0) * frac
            st = self.step(eps)
            if callback is not None:
                callback(st)
            if log_every and (t == 0 or (t + 1) % log_every == 0 or t == n_steps - 1):
                line = (f"{st.step:>6} {st.energy:>12.6f} {st.error:>9.2e} "
                        f"{st.variance:>10.2e} {st.acceptance:>5.2f}")
                if exact is not None:
                    line += f" {abs(st.energy - exact) / abs(exact):>9.2e}"
                print(line)
        return self.history
