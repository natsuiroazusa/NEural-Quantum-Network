"""
Lattice geometries.

A lattice is just a set of N sites plus bond lists.  All bond lists are plain
NumPy int arrays of shape (n_bonds, 2) and are deduplicated, so small periodic
systems (e.g. L = 2) never double count a bond.

  * ``Hypercubic(L, dim)`` — chain / square / cubic lattice, PBC or OBC
  * ``Triangular(Lx, Ly)`` — frustrated, non-bipartite 2D lattice
  * ``Graph(N, edges)``    — any custom bond list
"""
from __future__ import annotations

import itertools
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np


def _dedupe(pairs: Iterable[Tuple[int, int]]) -> np.ndarray:
    seen = set()
    for i, j in pairs:
        if i == j:
            continue
        seen.add((min(i, j), max(i, j)))
    if not seen:
        return np.zeros((0, 2), dtype=np.int64)
    return np.array(sorted(seen), dtype=np.int64)


class Graph:
    """Generic lattice defined by an explicit bond list."""

    def __init__(
        self,
        n_sites: int,
        edges: Sequence[Tuple[int, int]],
        next_edges: Optional[Sequence[Tuple[int, int]]] = None,
        sublattice: Optional[Sequence[int]] = None,
        name: str = "graph",
    ):
        self.N = int(n_sites)
        self.bonds = _dedupe(edges)
        self.next_bonds = _dedupe(next_edges or [])
        self.name = name
        if sublattice is None:
            sublattice = self._two_colour()
        self.sublattice = None if sublattice is None else np.asarray(sublattice, dtype=np.int64)

    # -------------------------------------------------------------- info
    @property
    def is_bipartite(self) -> bool:
        """True if every nearest-neighbour bond joins the two sublattices."""
        if self.sublattice is None:
            return False
        s = self.sublattice
        return bool(np.all(s[self.bonds[:, 0]] != s[self.bonds[:, 1]]))

    def translations(self) -> np.ndarray:
        """(T, N) permutation table; row t maps site i -> T_t(i).
        Generic graphs only know the identity."""
        return np.arange(self.N)[None, :]

    def neighbours(self, i: int) -> np.ndarray:
        b = self.bonds
        return np.concatenate([b[b[:, 0] == i, 1], b[b[:, 1] == i, 0]])

    def __repr__(self) -> str:
        return f"{self.name}(N={self.N}, bonds={len(self.bonds)}, bipartite={self.is_bipartite})"

    # ----------------------------------------------------------- helpers
    def _two_colour(self) -> Optional[np.ndarray]:
        """BFS 2-colouring; returns None if the graph is not bipartite."""
        colour = -np.ones(self.N, dtype=np.int64)
        adj = [[] for _ in range(self.N)]
        for i, j in self.bonds:
            adj[i].append(j)
            adj[j].append(i)
        for start in range(self.N):
            if colour[start] >= 0:
                continue
            colour[start] = 0
            stack = [start]
            while stack:
                u = stack.pop()
                for v in adj[u]:
                    if colour[v] < 0:
                        colour[v] = 1 - colour[u]
                        stack.append(v)
                    elif colour[v] == colour[u]:
                        return None
        return colour


class Hypercubic(Graph):
    """
    d-dimensional hypercubic lattice (chain, square, cubic).

    Parameters
    ----------
    L   : linear size (int) or per-axis sizes (tuple)
    dim : number of dimensions (ignored if L is a tuple)
    pbc : periodic boundary conditions (bool or per-axis tuple)

    Sites are numbered in C order: site = ravel_multi_index(coords, shape).
    ``next_bonds`` holds the diagonal (next-nearest) neighbours for d >= 2,
    used by the J1-J2 model.
    """

    def __init__(self, L: Union[int, Sequence[int]], dim: int = 1,
                 pbc: Union[bool, Sequence[bool]] = True):
        shape = (int(L),) * dim if np.isscalar(L) else tuple(int(x) for x in L)
        dim = len(shape)
        pbc_t = (bool(pbc),) * dim if np.isscalar(pbc) else tuple(bool(p) for p in pbc)
        self.shape = shape
        self.dim = dim
        self.pbc = pbc_t
        self.coords = np.array(list(itertools.product(*[range(n) for n in shape])), dtype=np.int64)
        n_sites = int(np.prod(shape))

        def shifted(c, delta):
            out = []
            for ax in range(dim):
                x = c[ax] + delta[ax]
                if 0 <= x < shape[ax]:
                    out.append(x)
                elif pbc_t[ax]:
                    out.append(x % shape[ax])
                else:
                    return None
            return int(np.ravel_multi_index(out, shape))

        nn, nnn = [], []
        unit = [tuple(int(a == ax) for a in range(dim)) for ax in range(dim)]
        diag = []
        for a, b in itertools.combinations(range(dim), 2):
            for sb in (1, -1):
                d = [0] * dim
                d[a], d[b] = 1, sb
                diag.append(tuple(d))
        for i, c in enumerate(self.coords):
            for d in unit:
                j = shifted(c, d)
                if j is not None:
                    nn.append((i, j))
            for d in diag:
                j = shifted(c, d)
                if j is not None:
                    nnn.append((i, j))

        # Sublattice from coordinate parity; only a valid 2-colouring when
        # each periodic axis has even length (checked by is_bipartite).
        parity = self.coords.sum(axis=1) % 2
        name = {1: "Chain", 2: "Square", 3: "Cubic"}.get(dim, f"Hypercubic{dim}D")
        super().__init__(n_sites, nn, nnn, sublattice=parity, name=f"{name}{shape}")

    def translations(self) -> np.ndarray:
        """All lattice translations along periodic axes (identity on open axes)."""
        ranges = [range(n) if p else range(1) for n, p in zip(self.shape, self.pbc)]
        perms = []
        for shift in itertools.product(*ranges):
            moved = (self.coords + np.array(shift)) % np.array(self.shape)
            perms.append(np.ravel_multi_index(moved.T, self.shape))
        return np.array(perms, dtype=np.int64)


class Triangular(Graph):
    """
    Triangular lattice on an Lx x Ly torus (or open), built as a square lattice
    plus one diagonal per plaquette.  Not bipartite: frustrated for an
    antiferromagnet, so a positive-amplitude ansatz is not enough there.
    """

    def __init__(self, Lx: int, Ly: int, pbc: bool = True):
        self.shape = (Lx, Ly)
        self.pbc = pbc
        idx = lambda x, y: x * Ly + y  # noqa: E731
        edges = []
        for x in range(Lx):
            for y in range(Ly):
                for dx, dy in ((1, 0), (0, 1), (1, -1)):
                    X, Y = x + dx, y + dy
                    if not pbc and not (0 <= X < Lx and 0 <= Y < Ly):
                        continue
                    edges.append((idx(x, y), idx(X % Lx, Y % Ly)))
        super().__init__(Lx * Ly, edges, sublattice=None, name=f"Triangular({Lx},{Ly})")

    def translations(self) -> np.ndarray:
        if not self.pbc:
            return np.arange(self.N)[None, :]
        Lx, Ly = self.shape
        x, y = np.divmod(np.arange(self.N), Ly)
        return np.array([((x + dx) % Lx) * Ly + (y + dy) % Ly
                         for dx in range(Lx) for dy in range(Ly)], dtype=np.int64)


def chain(N: int, pbc: bool = True) -> Hypercubic:
    return Hypercubic(N, dim=1, pbc=pbc)


def square(L: int, pbc: bool = True) -> Hypercubic:
    return Hypercubic(L, dim=2, pbc=pbc)


def cubic(L: int, pbc: bool = True) -> Hypercubic:
    return Hypercubic(L, dim=3, pbc=pbc)
