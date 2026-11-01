"""
Spin-1/2 Hamiltonians in the sigma^z basis (Pauli-matrix convention).

Every Hamiltonian is described by

  * ``diagonal(be, s)``          -> (Ns,)    H_{s,s}
  * ``terms``                    -> list of OffDiag groups.  Group ``t`` has a
                                    flip table ``t.flips`` of shape (C, k): the
                                    connected configuration s' is obtained from
                                    s by flipping the k sites in a row.
  * ``offdiag(be, s, t)``        -> (Ns, C)  H_{s,s'} for every connection
                                    (zero where the move is not allowed)

That is all the VMC driver needs:  E_loc(s) = H_ss + sum_s' H_ss' psi(s')/psi(s).
The same interface also builds the sparse matrix for exact diagonalisation, so
the variational and exact numbers are guaranteed to refer to the same model.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .lattice import Graph


@dataclass
class OffDiag:
    flips: np.ndarray        # (C, k) int — sites flipped by each connection
    name: str = ""


class Hamiltonian:
    N: int
    terms: List[OffDiag]
    conserves_sz: bool = False

    def __init__(self):
        self._cache = {}

    # device copies of NumPy index/coupling arrays, cached per backend
    def _dev(self, be, key, arr, dtype=None):
        ck = (be.name, id(be), key)
        if ck not in self._cache:
            self._cache[ck] = be.asarray(arr, dtype=dtype)
        return self._cache[ck]

    def diagonal(self, be, s):
        raise NotImplementedError

    def offdiag(self, be, s, term: OffDiag):
        raise NotImplementedError

    @property
    def is_stoquastic(self) -> bool:
        """True if every off-diagonal element is <= 0 (ground state >= 0)."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    def to_sparse(self, max_sites: int = 22):
        """Sparse matrix in the full 2^N basis (bit b_i=0 <-> sigma_i=+1)."""
        from .exact import build_sparse  # local import to avoid a cycle
        return build_sparse(self, max_sites=max_sites)


class TFIM(Hamiltonian):
    r"""
    Transverse-field Ising model on any lattice

        H = -J \sum_<ij> s^z_i s^z_j  -  h \sum_i s^x_i  -  hz \sum_i s^z_i

    (J > 0 ferromagnetic).  Stoquastic for h >= 0.
    """

    def __init__(self, lattice: Graph, J: float = 1.0, h: float = 1.0, hz: float = 0.0):
        super().__init__()
        self.lattice, self.N = lattice, lattice.N
        self.J, self.h, self.hz = float(J), float(h), float(hz)
        self.terms = [OffDiag(np.arange(self.N)[:, None], "sx")] if self.h != 0 else []

    def diagonal(self, be, s):
        b = self._dev(be, "bonds", self.lattice.bonds)
        out = -self.J * (s[:, b[:, 0]] * s[:, b[:, 1]]).sum(axis=1)
        if self.hz != 0:
            out = out - self.hz * s.sum(axis=1)
        return out

    def offdiag(self, be, s, term):
        return be.xp.full(s.shape, -self.h, dtype=s.dtype)

    @property
    def is_stoquastic(self):
        return self.h >= 0

    def __repr__(self):
        return f"TFIM({self.lattice}, J={self.J}, h={self.h}, hz={self.hz})"


class Heisenberg(Hamiltonian):
    r"""
    XXZ / Heisenberg / J1-J2 model

        H = J1 \sum_<ij>  (s^x s^x + s^y s^y + Delta s^z s^z)
          + J2 \sum_<<ij>> (s^x s^x + s^y s^y + Delta s^z s^z)

    with Pauli matrices s.  (Multiply by 1/4 for spin-1/2 operators S.)
    s^x s^x + s^y s^y = 2 (s^+ s^- + s^- s^+) exchanges antiparallel spins with
    matrix element 2J.

    marshall : apply the Marshall sign rule (rotate one sublattice by pi about
               z).  Every exchange across the two sublattices changes sign, so
               on a bipartite lattice with J2 = 0, J1 > 0 the Hamiltonian
               becomes stoquastic and a positive-amplitude RBM can represent
               the ground state.
    """

    conserves_sz = True

    def __init__(self, lattice: Graph, J1: float = 1.0, J2: float = 0.0,
                 Delta: float = 1.0, marshall: Optional[bool] = None):
        super().__init__()
        self.lattice, self.N = lattice, lattice.N
        self.J1, self.J2, self.Delta = float(J1), float(J2), float(Delta)
        if J2 != 0 and len(lattice.next_bonds) == 0:
            raise ValueError("J2 != 0 but the lattice has no next-nearest bonds")
        if marshall is None:
            marshall = lattice.is_bipartite
        if marshall and lattice.sublattice is None:
            raise ValueError("Marshall sign rule needs a sublattice labelling")
        self.marshall = bool(marshall)

        bonds, Js = [lattice.bonds], [np.full(len(lattice.bonds), self.J1)]
        if self.J2 != 0:
            bonds.append(lattice.next_bonds)
            Js.append(np.full(len(lattice.next_bonds), self.J2))
        self._bonds = np.concatenate(bonds)
        self._J = np.concatenate(Js)
        # Off-diagonal coefficient per bond, with the Marshall sign folded in
        sign = np.ones(len(self._bonds))
        if self.marshall:
            sl = lattice.sublattice
            sign = np.where(sl[self._bonds[:, 0]] != sl[self._bonds[:, 1]], -1.0, 1.0)
        self._coef = 2.0 * self._J * sign
        self.terms = [OffDiag(self._bonds, "exchange")]
        if self.marshall and not self.is_stoquastic:
            warnings.warn(
                "Hamiltonian is not stoquastic even after the Marshall rotation "
                "(frustrated lattice or J2 != 0): use a complex RBM.",
                stacklevel=2,
            )

    def diagonal(self, be, s):
        b = self._dev(be, "bonds", self._bonds)
        J = self._dev(be, "J", self._J, s.dtype)
        return self.Delta * ((s[:, b[:, 0]] * s[:, b[:, 1]]) * J).sum(axis=1)

    def offdiag(self, be, s, term):
        b = self._dev(be, "bonds", self._bonds)
        c = self._dev(be, "coef", self._coef, s.dtype)
        anti = (s[:, b[:, 0]] != s[:, b[:, 1]]).astype(s.dtype)   # (Ns, C)
        return anti * c

    @property
    def is_stoquastic(self):
        return bool(np.all(self._coef <= 0))

    def __repr__(self):
        return (f"Heisenberg({self.lattice}, J1={self.J1}, J2={self.J2}, "
                f"Delta={self.Delta}, marshall={self.marshall})")
