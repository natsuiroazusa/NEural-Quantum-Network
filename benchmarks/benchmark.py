"""
Benchmark suite: VMC energies vs exact results across models / lattices.

    python benchmarks/benchmark.py                 # all cases, auto backend
    python benchmarks/benchmark.py --backend mlx --only tfim_square
    python benchmarks/benchmark.py --quick         # fewer steps

Writes benchmarks/results_<backend>.md with one row per case.
"""
import argparse
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import nqs  # noqa: E402

# name: (lattice factory, hamiltonian factory, model kwargs, sampler, vmc kwargs)
CASES = {
    "tfim_chain20_critical": dict(
        lat=lambda: nqs.chain(20), H=lambda l: nqs.TFIM(l, h=1.0),
        model=dict(symmetric=False, alpha=2), sampler="gibbs"),
    "tfim_square4_critical": dict(
        lat=lambda: nqs.square(4), H=lambda l: nqs.TFIM(l, h=3.044),
        model=dict(symmetric=True, alpha=2), sampler="gibbs"),
    "tfim_cubic_3x3x2": dict(
        lat=lambda: nqs.Hypercubic((3, 3, 2)), H=lambda l: nqs.TFIM(l, h=5.0),
        model=dict(symmetric=True, alpha=2), sampler="gibbs"),
    "tfim_square4_longitudinal": dict(
        lat=lambda: nqs.square(4), H=lambda l: nqs.TFIM(l, h=2.0, hz=0.5),
        model=dict(symmetric=True, alpha=2), sampler="gibbs"),
    "tfim_triangular4_AFM": dict(   # frustrated but stoquastic
        lat=lambda: nqs.Triangular(4, 4), H=lambda l: nqs.TFIM(l, J=-1.0, h=1.0),
        model=dict(symmetric=True, alpha=4), sampler="flip"),
    "heisenberg_chain16": dict(
        lat=lambda: nqs.chain(16), H=lambda l: nqs.Heisenberg(l),
        model=dict(symmetric=True, alpha=2), sampler="exchange"),
    "xxz_chain16_Delta0.5": dict(
        lat=lambda: nqs.chain(16), H=lambda l: nqs.Heisenberg(l, Delta=0.5),
        model=dict(symmetric=True, alpha=2), sampler="exchange"),
    "heisenberg_square4": dict(
        lat=lambda: nqs.square(4), H=lambda l: nqs.Heisenberg(l),
        model=dict(symmetric=True, alpha=2), sampler="exchange"),
    "j1j2_square4_J2=0.5_real": dict(
        lat=lambda: nqs.square(4), H=lambda l: nqs.Heisenberg(l, J2=0.5),
        model=dict(symmetric=True, alpha=4), sampler="exchange"),
    "j1j2_square4_J2=0.5_complex": dict(
        lat=lambda: nqs.square(4), H=lambda l: nqs.Heisenberg(l, J2=0.5),
        model=dict(symmetric=True, alpha=4, complex_params=True), sampler="exchange"),
}


def run_case(name, cfg, be, steps, samples):
    lat = cfg["lat"]()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H = cfg["H"](lat)
    E0, _ = nqs.ground_state(H)
    exact = E0 / lat.N
    mk = dict(cfg["model"])
    sym = mk.pop("symmetric")
    be.seed(0)
    model = nqs.SymmetricRBM(be, lat, **mk) if sym else nqs.RBM(be, lat.N, **mk)
    if cfg["sampler"] == "gibbs":
        smp = nqs.GibbsSampler(model, n_chains=samples, sweeps=10)
    else:
        smp = nqs.MetropolisSampler(model, n_chains=samples, move=cfg["sampler"], lattice=lat)
    vmc = nqs.VMC(H, model, smp, n_samples=samples, lr=0.05, diag_shift=0.01,
                  diag_shift_end=0.001)
    t = time.time()
    hist = vmc.run(steps, log_every=0)
    wall = time.time() - t
    E, err = hist.tail_energy(0.2)
    return dict(case=name, lattice=repr(lat).split("(N")[0], N=lat.N, params=model.n_params,
                exact=exact, vmc=E, err=err, rel=abs(E - exact) / abs(exact),
                ms_per_step=1000 * wall / steps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="auto")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args()
    if a.quick:
        a.steps, a.samples = 150, 500
    be = nqs.Backend(a.backend)
    rows = []
    for name, cfg in CASES.items():
        if a.only and not any(o in name for o in a.only):
            continue
        r = run_case(name, cfg, be, a.steps, a.samples)
        rows.append(r)
        print(f"{r['case']:<30} N={r['N']:>3} P={r['params']:>5}  exact {r['exact']:.5f}  "
              f"vmc {r['vmc']:.5f}+-{r['err']:.5f}  rel {r['rel']:.1e}  {r['ms_per_step']:.0f} ms/step",
              flush=True)
    out = os.path.join(os.path.dirname(__file__), f"results_{be.name}.md")
    with open(out, "w") as f:
        f.write(f"Backend: {be}; {a.steps} SR steps, {a.samples} samples/step; "
                f"energy = mean of last 20% of steps.\n\n")
        f.write("| case | N | params | exact E/N | VMC E/N | rel. error | ms/step |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['case']} | {r['N']} | {r['params']} | {r['exact']:.5f} | "
                    f"{r['vmc']:.5f} ± {r['err']:.5f} | {r['rel']:.1e} | {r['ms_per_step']:.0f} |\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
