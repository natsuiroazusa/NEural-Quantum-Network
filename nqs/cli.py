"""
Command-line driver.

Examples
--------
  # 1D TFIM at criticality, 50 sites (the original main.py setup)
  python -m nqs.cli --model tfim --lattice chain --L 50 --alpha 2 --steps 400

  # 10x10 TFIM, translation-symmetric RBM, on a CUDA GPU
  python -m nqs.cli --model tfim --lattice square --L 10 --h 3.04 \
      --symmetric --alpha 2 --backend cupy

  # 4x4 Heisenberg antiferromagnet with exact-diagonalisation check
  python -m nqs.cli --model heisenberg --lattice square --L 4 --symmetric --alpha 2 --ed

  # J1-J2 with a complex RBM
  python -m nqs.cli --model heisenberg --J2 0.5 --lattice square --L 4 \
      --symmetric --alpha 4 --complex --ed
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import numpy as np

from . import (Backend, Hypercubic, Triangular, TFIM, Heisenberg, RBM, SymmetricRBM,
               GibbsSampler, MetropolisSampler, ExactSampler, VMC, measure,
               jw_exact_energy, ground_state)


def build_parser():
    p = argparse.ArgumentParser(description="RBM neural quantum states with VMC + SR")
    g = p.add_argument_group("system")
    g.add_argument("--model", choices=["tfim", "heisenberg"], default="tfim")
    g.add_argument("--lattice", choices=["chain", "square", "cubic", "triangular"], default="chain")
    g.add_argument("--L", type=int, nargs="+", default=[20],
                   help="linear size, or one size per axis")
    g.add_argument("--obc", action="store_true", help="open boundary conditions")
    g.add_argument("--J", type=float, default=1.0, help="TFIM coupling / Heisenberg J1")
    g.add_argument("--h", type=float, default=1.0, help="TFIM transverse field")
    g.add_argument("--hz", type=float, default=0.0, help="TFIM longitudinal field")
    g.add_argument("--J2", type=float, default=0.0, help="Heisenberg next-nearest coupling")
    g.add_argument("--Delta", type=float, default=1.0, help="XXZ anisotropy")
    g.add_argument("--no-marshall", action="store_true")

    g = p.add_argument_group("ansatz")
    g.add_argument("--alpha", type=float, default=2.0, help="hidden density / feature count")
    g.add_argument("--symmetric", action="store_true", help="translation-invariant RBM")
    g.add_argument("--complex", action="store_true", help="complex parameters")
    g.add_argument("--init-scale", type=float, default=0.01)

    g = p.add_argument_group("sampling")
    g.add_argument("--sampler", choices=["auto", "gibbs", "flip", "exchange", "exact"], default="auto")
    g.add_argument("--samples", type=int, default=1000)
    g.add_argument("--sweeps", type=int, default=None)
    g.add_argument("--burn", type=int, default=50)

    g = p.add_argument_group("optimiser")
    g.add_argument("--steps", type=int, default=300)
    g.add_argument("--lr", type=float, default=0.05)
    g.add_argument("--shift", type=float, default=0.01, help="SR diagonal shift (start)")
    g.add_argument("--shift-end", type=float, default=0.001)
    g.add_argument("--solver", choices=["auto", "dense", "minsr", "cg"], default="auto")
    g.add_argument("--clip", type=float, default=0.5, help="max |lr*update| per step (0 = off)")

    g = p.add_argument_group("run")
    g.add_argument("--backend", choices=["auto", "numpy", "cupy", "mlx"], default="auto")
    g.add_argument("--dtype", choices=["float32", "float64"], default=None)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--ed", action="store_true", help="compare with exact diagonalisation")
    g.add_argument("--log-every", type=int, default=50)
    g.add_argument("--measure", type=int, default=4000, help="samples for final observables")
    g.add_argument("--out", default=None, help="directory for history.json / params.npz")
    g.add_argument("--load", default=None, help="initialise from a params.npz")
    return p


def build_lattice(a):
    L = a.L if len(a.L) > 1 else a.L[0]
    pbc = not a.obc
    if a.lattice == "triangular":
        Lx, Ly = (a.L * 2)[:2]
        return Triangular(Lx, Ly, pbc=pbc)
    dim = {"chain": 1, "square": 2, "cubic": 3}[a.lattice]
    return Hypercubic(L, dim=dim, pbc=pbc)


def build_hamiltonian(a, lat):
    if a.model == "tfim":
        return TFIM(lat, J=a.J, h=a.h, hz=a.hz)
    marshall = None if not a.no_marshall else False
    if marshall is None and not lat.is_bipartite:
        marshall = False
    return Heisenberg(lat, J1=a.J, J2=a.J2, Delta=a.Delta, marshall=marshall)


def build_sampler(a, H, model, lat):
    kind = a.sampler
    if kind == "auto":
        if H.conserves_sz:
            kind = "exchange"
        elif not model.is_complex:
            kind = "gibbs"
        else:
            kind = "flip"
    if kind == "exact":
        sec = 0 if H.conserves_sz and lat.N % 2 == 0 else None
        return ExactSampler(model, sector_sz=sec)
    if kind == "gibbs":
        return GibbsSampler(model, n_chains=a.samples, sweeps=a.sweeps or 10, n_burn=a.burn)
    return MetropolisSampler(model, n_chains=a.samples, move=kind, lattice=lat,
                             sweeps=a.sweeps or 1, n_burn=a.burn)


def main(argv=None):
    a = build_parser().parse_args(argv)
    be = Backend(a.backend, dtype=a.dtype, seed=a.seed)
    lat = build_lattice(a)
    with warnings.catch_warnings():
        if a.complex:
            warnings.simplefilter("ignore")
        H = build_hamiltonian(a, lat)
    if a.symmetric:
        model = SymmetricRBM(be, lat, alpha=int(a.alpha), complex_params=a.complex, scale=a.init_scale)
    else:
        model = RBM(be, lat.N, alpha=a.alpha, complex_params=a.complex, scale=a.init_scale)
    if a.load:
        model.load_state_dict(np.load(a.load))
    sampler = build_sampler(a, H, model, lat)

    print("=" * 64)
    print(f"{H}\n{model}  backend={be}  sampler={type(sampler).__name__}"
          f"{'(' + sampler.move + ')' if hasattr(sampler, 'move') else ''}")
    if not H.is_stoquastic and not model.is_complex:
        print("WARNING: non-stoquastic Hamiltonian with a positive real ansatz; "
              "use --complex for the correct sign structure")
    print("=" * 64)

    exact = None
    if a.ed:
        t = time.time()
        E0, _ = ground_state(H)
        exact = E0 / lat.N
        print(f"ED  E/N = {exact:.8f}   ({time.time() - t:.1f}s)")
    elif a.model == "tfim" and a.lattice == "chain" and not a.obc and a.hz == 0 and lat.N % 2 == 0:
        exact = jw_exact_energy(lat.N, a.h, a.J) / lat.N
        print(f"Jordan-Wigner exact  E/N = {exact:.8f}")

    vmc = VMC(H, model, sampler, n_samples=a.samples, lr=a.lr, diag_shift=a.shift,
              diag_shift_end=a.shift_end, solver=a.solver,
              max_update_norm=a.clip if a.clip > 0 else None)
    t0 = time.time()
    hist = vmc.run(a.steps, log_every=a.log_every, exact=exact)
    wall = time.time() - t0

    Etail, Eerr = hist.tail_energy(0.2)
    print(f"\nE/N (mean of last 20%) = {Etail:.6f} +- {Eerr:.6f}")
    if exact is not None:
        print(f"exact E/N              = {exact:.6f}   rel. error {abs(Etail - exact) / abs(exact):.2e}")
    print(f"wall time {wall:.1f}s  ({wall / a.steps * 1000:.0f} ms/step)")

    obs = {}
    if a.measure:
        obs = measure(H, model, sampler, a.measure, lattice=lat)
        print("\nobservables:")
        for k, (m, e) in obs.items():
            print(f"  {k:<16} {m: .6f}" + ("" if np.isnan(e) else f" +- {e:.6f}"))

    if a.out:
        os.makedirs(a.out, exist_ok=True)
        np.savez(os.path.join(a.out, "params.npz"), **model.state_dict())
        with open(os.path.join(a.out, "history.json"), "w") as f:
            json.dump({"args": vars(a), "exact": exact, "wall_time": wall,
                       "history": [s.as_dict for s in hist.stats],
                       "observables": obs}, f, indent=1)
        print(f"\nsaved to {a.out}/")
    return hist


if __name__ == "__main__":
    main()
