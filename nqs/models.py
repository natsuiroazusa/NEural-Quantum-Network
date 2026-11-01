r"""
Neural-network wave functions.

RBM convention (same as the original rbm.py):

    ln Psi(s) = 1/2 [ sum_i a_i s_i + sum_j ln 2cosh(theta_j) ],
    theta_j   = sum_i W_ij s_i + b_j

so that |Psi|^2 = F_rbm(s) for real parameters and block Gibbs sampling is
exact.  (The additive constant ln 2 per hidden unit is dropped: it cancels in
every ratio and derivative.)

With ``complex_params=True`` the parameters are complex and Psi carries a
phase, which is required for non-stoquastic Hamiltonians (frustrated lattices,
J1-J2, Heisenberg without the Marshall rotation).  The ansatz is holomorphic
in the parameters, so SR uses the complex quantum geometric tensor.

``SymmetricRBM`` ties the weights across lattice translations (Carleo & Troyer
2017): alpha feature filters w_f, each applied at every translation.  The
parameter count drops from ~alpha N^2 to ~alpha N and the state is exactly
translation invariant.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .backend import Backend


class RBM:
    def __init__(self, be: Backend, N: int, alpha: float = 1.0,
                 complex_params: bool = False, scale: float = 0.01):
        self.be = be
        self.N = int(N)
        self.alpha = alpha
        self.M = max(1, int(round(alpha * N)))
        self.is_complex = bool(complex_params)
        self.dtype = be.complex_dtype if self.is_complex else be.real_dtype
        self.params: Dict[str, object] = {}
        for name, shape in self.param_shapes():
            self.params[name] = self._random(shape, scale)
        self._invalidate()

    # ------------------------------------------------------------ params
    def param_shapes(self) -> List[Tuple[str, tuple]]:
        return [("a", (self.N,)), ("b", (self.M,)), ("W", (self.N, self.M))]

    def _random(self, shape, scale):
        x = self.be.normal(shape, scale)
        if self.is_complex:
            x = x.astype(self.dtype) + 1j * self.be.normal(shape, scale).astype(self.dtype)
        return x

    @property
    def n_params(self) -> int:
        return int(sum(np.prod(s) for _, s in self.param_shapes()))

    def get_flat(self):
        xp = self.be.xp
        return xp.concatenate([self.params[n].reshape(-1) for n, _ in self.param_shapes()])

    def set_flat(self, flat):
        off = 0
        for name, shape in self.param_shapes():
            n = int(np.prod(shape))
            self.params[name] = flat[off:off + n].reshape(shape)
            off += n
        self._invalidate()

    def update(self, delta, lr: float):
        """p <- p - lr * delta (delta flat, same ordering as get_flat)."""
        self.set_flat(self.get_flat() - lr * delta.astype(self.dtype))

    def _invalidate(self):
        self._full = None
        self.be.sync(*self.params.values())

    def full(self):
        """(a, b, W) as dense visible/hidden arrays."""
        p = self.params
        return p["a"], p["b"], p["W"]

    def _full_cached(self):
        if self._full is None:
            self._full = self.full()
            self.be.sync(*self._full)
        return self._full

    # ----------------------------------------------------------- forward
    def _s(self, s):
        return s.astype(self.dtype) if self.is_complex else s

    def theta(self, s):
        a, b, W = self._full_cached()
        return self._s(s) @ W + b

    def log_psi(self, s, theta=None):
        a, b, W = self._full_cached()
        if theta is None:
            theta = self.theta(s)
        return 0.5 * (self._s(s) @ a + self.be.logcosh(theta).sum(axis=-1))

    def log_ratio_flips(self, s, flips, theta=None, max_elems: int = 1 << 24):
        """
        ln Psi(s') - ln Psi(s) for every sample and every connection.

        s     : (Ns, N) configurations
        flips : (C, k) backend int array; s' flips the k sites of a row
        Returns (Ns, C).  Work is chunked over C so the (Ns, C, M)
        intermediate never exceeds ``max_elems`` entries.
        """
        xp = self.be.xp
        a, b, W = self._full_cached()
        if theta is None:
            theta = self.theta(s)
        lc0 = self.be.logcosh(theta).sum(axis=-1)                  # (Ns,)
        Ns, C = s.shape[0], flips.shape[0]
        step = max(1, max_elems // max(1, Ns * self.M))
        out = []
        for c0 in range(0, C, step):
            f = flips[c0:c0 + step]                                  # (c, k)
            sf = self._s(s[:, f])                                    # (Ns, c, k)
            dth = -2.0 * xp.einsum("sck,ckm->scm", sf, W[f])         # (Ns, c, M)
            da = -2.0 * (sf * a[f]).sum(axis=-1)                     # (Ns, c)
            lc = self.be.logcosh(theta[:, None, :] + dth).sum(axis=-1)
            out.append(0.5 * (da + lc - lc0[:, None]))
        return out[0] if len(out) == 1 else xp.concatenate(out, axis=1)

    def propose(self, s, theta, sites):
        """
        Per-chain move for Metropolis: flip sites[n, :] in chain n.
        Returns (d ln Psi (Ns,), d theta (Ns, M)).
        """
        xp = self.be.xp
        a, b, W = self._full_cached()
        sv = self._s(xp.take_along_axis(s, sites, axis=1))           # (Ns, k)
        dth = -2.0 * (sv[:, :, None] * W[sites]).sum(axis=1)         # (Ns, M)
        da = -2.0 * (sv * a[sites]).sum(axis=1)
        lc = self.be.logcosh(theta + dth).sum(axis=-1) - self.be.logcosh(theta).sum(axis=-1)
        return 0.5 * (da + lc), dth

    # ------------------------------------------------------- derivatives
    def log_derivs(self, s):
        """O_k(s) = d ln Psi / d p_k, flattened: (Ns, n_params)."""
        xp = self.be.xp
        t = xp.tanh(self.theta(s))
        ss = self._s(s)
        Ns = s.shape[0]
        Oa = 0.5 * ss
        Ob = 0.5 * t
        OW = (0.5 * ss[:, :, None] * t[:, None, :]).reshape(Ns, -1)
        return xp.concatenate([Oa, Ob, OW], axis=1)

    # ------------------------------------------------------------- I/O
    def state_dict(self) -> Dict[str, np.ndarray]:
        return {k: self.be.to_numpy(v) for k, v in self.params.items()}

    def load_state_dict(self, d) -> None:
        for name, shape in self.param_shapes():
            arr = np.asarray(d[name])
            if arr.shape != tuple(shape):
                raise ValueError(f"{name}: expected {shape}, got {arr.shape}")
            self.params[name] = self.be.asarray(arr.astype(np.complex128 if self.is_complex else np.float64),
                                                dtype=self.dtype)
        self._invalidate()

    def __repr__(self):
        kind = "complex" if self.is_complex else "real"
        return f"{type(self).__name__}(N={self.N}, M={self.M}, {kind}, params={self.n_params})"


class SymmetricRBM(RBM):
    """
    Translation-invariant RBM.  Hidden unit (f, t) sees filter w_f translated
    by T_t:   theta_{f,t} = sum_i w_{f,i} s_{T_t(i)} + b_f.
    Parameters: a (1,), b (F,), w (F, N);  M = F * n_translations.
    """

    def __init__(self, be: Backend, lattice, alpha: int = 1,
                 complex_params: bool = False, scale: float = 0.01):
        self.perm_np = np.asarray(lattice.translations())
        self.T = self.perm_np.shape[0]
        self.F = max(1, int(alpha))
        self.perm = be.asarray(self.perm_np)
        self.perm_inv = be.asarray(np.argsort(self.perm_np, axis=1))
        super().__init__(be, lattice.N, alpha=alpha, complex_params=complex_params, scale=scale)
        self.M = self.F * self.T

    def param_shapes(self):
        return [("a", (1,)), ("b", (self.F,)), ("w", (self.F, self.N))]

    def full(self):
        xp = self.be.xp
        p = self.params
        a = p["a"] * xp.ones((self.N,), dtype=self.dtype)
        b = xp.repeat(p["b"], self.T)                                  # (F*T,)
        # W[j, (f,t)] = w[f, Tinv_t(j)]
        W = p["w"][:, self.perm_inv]                                   # (F, T, N)
        W = W.transpose(2, 0, 1).reshape(self.N, self.F * self.T)
        return a, b, W

    def log_derivs(self, s):
        xp = self.be.xp
        Ns = s.shape[0]
        t = xp.tanh(self.theta(s)).reshape(Ns, self.F, self.T)
        ss = self._s(s)
        Oa = 0.5 * ss.sum(axis=1, keepdims=True)
        Ob = 0.5 * t.sum(axis=2)
        sp = ss[:, self.perm]                                          # (Ns, T, N)
        Ow = 0.5 * xp.einsum("sft,stn->sfn", t, sp).reshape(Ns, -1)
        return xp.concatenate([Oa, Ob, Ow], axis=1)
