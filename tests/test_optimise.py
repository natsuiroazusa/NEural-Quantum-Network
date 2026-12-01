"""End-to-end: short optimisations must reach the exact ground-state energy."""
import json
import os

import numpy as np
import pytest

import nqs
from nqs.cli import main as cli_main


def _rel(vmc, exact):
    return abs(vmc - exact) / abs(exact)


def test_tfim_square3_gibbs():
    be = nqs.Backend("numpy", seed=0)
    lat = nqs.square(3)
    H = nqs.TFIM(lat, h=3.0)
    E0 = nqs.ground_state(H)[0] / lat.N
    m = nqs.RBM(be, lat.N, alpha=2)
    v = nqs.VMC(H, m, nqs.GibbsSampler(m, n_chains=500, sweeps=5), n_samples=500)
    v.run(150, log_every=0)
    assert _rel(v.history.tail_energy()[0], E0) < 2e-3


@pytest.mark.parametrize("solver", ["dense", "minsr", "cg"])
def test_heisenberg_chain_exact_sampler(solver):
    """Exact sampling removes MCMC noise; all three SR solvers must agree."""
    be = nqs.Backend("numpy", seed=0)
    lat = nqs.chain(8)
    H = nqs.Heisenberg(lat)
    E0 = nqs.ground_state(H)[0] / lat.N
    m = nqs.SymmetricRBM(be, lat, alpha=2)
    smp = nqs.ExactSampler(m, sector_sz=0)
    v = nqs.VMC(H, m, smp, n_samples=1000, solver=solver)
    v.run(150, log_every=0)
    assert _rel(v.history.tail_energy()[0], E0) < 3e-3


def test_sr_solvers_identical():
    be = nqs.Backend("numpy", seed=0)
    rng = np.random.default_rng(0)
    for Ns, P in ((50, 200), (300, 40)):
        Oc = rng.standard_normal((Ns, P))
        Oc -= Oc.mean(0)
        Ec = rng.standard_normal(Ns)
        Ec -= Ec.mean()
        outs = []
        for solver in ("dense", "minsr", "cg"):
            m = type("M", (), {"is_complex": False})()
            v = nqs.VMC.__new__(nqs.VMC)
            v.be, v.model, v.solver, v._x0 = be, m, solver, None
            v.cg_tol, v.cg_maxiter = 1e-12, 5000
            outs.append(v.sr_direction(Oc, Ec, 0.05))
        assert np.allclose(outs[0], outs[1], atol=1e-8)
        assert np.allclose(outs[0], outs[2], atol=1e-6)


def test_cli_and_checkpoint(tmp_path):
    out = str(tmp_path / "run")
    cli_main(["--model", "heisenberg", "--lattice", "square", "--L", "2", "4",
              "--symmetric", "--alpha", "1", "--steps", "20", "--samples", "200",
              "--ed", "--log-every", "0", "--measure", "500", "--out", out,
              "--backend", "numpy"])
    d = json.load(open(os.path.join(out, "history.json")))
    assert len(d["history"]) == 20 and d["exact"] < 0
    p = np.load(os.path.join(out, "params.npz"))
    be = nqs.Backend("numpy")
    m = nqs.SymmetricRBM(be, nqs.Hypercubic((2, 4), dim=2), alpha=1)
    m.load_state_dict(p)
    assert np.allclose(m.params["w"], p["w"])
