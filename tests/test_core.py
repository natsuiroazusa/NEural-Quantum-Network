"""
Correctness tests.  Every fast/vectorised path is checked against a slow,
independent reference:

  * ED matrix  vs  explicit Kronecker products of Pauli matrices
  * RBM ratios / Metropolis proposals  vs  differences of log_psi
  * log-derivatives  vs  central finite differences
  * local energy  vs  (H psi)(s) / psi(s) with the exact dense H
  * samplers  vs  exact |psi|^2
  * JW formula  vs  ED
"""
import itertools

import numpy as np
import pytest

import nqs
from nqs.exact import all_configs, config_index

BACKENDS = ["numpy"]
try:
    import mlx.core  # noqa: F401
    BACKENDS.append("mlx")
except ImportError:  # pragma: no cover
    pass

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.diag([1.0, -1.0]).astype(complex)


def op(single, i, N):
    """Pauli on site i in the basis of all_configs (site i <-> bit i)."""
    mats = [np.eye(2)] * N
    mats[i] = single
    out = np.array([[1.0]])
    for m in reversed(mats):          # bit N-1 is most significant
        out = np.kron(out, m)
    return out


def dense_tfim(lat, J, h, hz):
    N = lat.N
    H = np.zeros((2 ** N, 2 ** N), dtype=complex)
    for i, j in lat.bonds:
        H -= J * op(SZ, i, N) @ op(SZ, j, N)
    for i in range(N):
        H -= h * op(SX, i, N) + hz * op(SZ, i, N)
    return H.real


def dense_heis(lat, J1, J2, Delta, marshall):
    N = lat.N
    H = np.zeros((2 ** N, 2 ** N), dtype=complex)
    for bonds, J in ((lat.bonds, J1), (lat.next_bonds, J2)):
        if J == 0:
            continue
        for i, j in bonds:
            H += J * (op(SX, i, N) @ op(SX, j, N) + op(SY, i, N) @ op(SY, j, N)
                      + Delta * op(SZ, i, N) @ op(SZ, j, N))
    if marshall:
        # U = prod_{i in B} s^z_i  maps H -> U H U
        U = np.eye(2 ** N, dtype=complex)
        for i in np.where(lat.sublattice == 1)[0]:
            U = U @ op(SZ, i, N)
        H = U @ H @ U
    return H.real


@pytest.mark.parametrize("lat", [nqs.chain(5), nqs.chain(4, pbc=False), nqs.square(2),
                                 nqs.Hypercubic((2, 3)), nqs.Triangular(2, 3)])
def test_tfim_matrix(lat):
    H = nqs.TFIM(lat, J=0.7, h=1.3, hz=0.2)
    assert np.allclose(H.to_sparse().toarray(), dense_tfim(lat, 0.7, 1.3, 0.2))


@pytest.mark.parametrize("lat,J2,marshall", [
    (nqs.chain(6), 0.0, True), (nqs.chain(5, pbc=False), 0.0, False),
    (nqs.square(2), 0.0, True), (nqs.Hypercubic((2, 4)), 0.5, True),
    (nqs.Hypercubic((2, 4)), 0.5, False), (nqs.Triangular(2, 3), 0.0, False)])
def test_heisenberg_matrix(lat, J2, marshall):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H = nqs.Heisenberg(lat, J1=1.0, J2=J2, Delta=0.8, marshall=marshall)
    assert np.allclose(H.to_sparse().toarray(), dense_heis(lat, 1.0, J2, 0.8, marshall))


def test_jw_matches_ed():
    for N in (6, 8, 10):
        for h in (0.5, 1.0, 2.0):
            E0, _ = nqs.ground_state(nqs.TFIM(nqs.chain(N), h=h))
            assert abs(E0 - nqs.jw_exact_energy(N, h, 1.0)) < 1e-8


def test_lattice_counts():
    assert len(nqs.square(4).bonds) == 32
    assert len(nqs.cubic(3).bonds) == 81
    assert len(nqs.chain(2).bonds) == 1           # no double counting
    assert nqs.square(4).is_bipartite and not nqs.square(3).is_bipartite
    assert not nqs.Triangular(3, 3).is_bipartite
    assert len(nqs.square(4).next_bonds) == 32
    T = nqs.square(3).translations()
    assert T.shape == (9, 9) and all(sorted(r) == list(range(9)) for r in T)


def _models(be, lat, complex_params):
    return [nqs.RBM(be, lat.N, alpha=1.5, complex_params=complex_params, scale=0.3),
            nqs.SymmetricRBM(be, lat, alpha=2, complex_params=complex_params, scale=0.3)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("cplx", [False, True])
def test_ratios_and_proposals(backend, cplx):
    be = nqs.Backend(backend, seed=3)
    lat = nqs.square(3)
    tol = 1e-9 if backend == "numpy" else 2e-4
    for m in _models(be, lat, cplx):
        s = be.asarray(all_configs(lat.N)[::7], dtype=be.real_dtype)
        lp = be.to_numpy(m.log_psi(s))
        sn = be.to_numpy(s)
        for flips in (np.array([[0], [4], [7]]), np.array([[1, 2], [3, 8]])):
            lr = be.to_numpy(m.log_ratio_flips(s, be.asarray(flips)))
            for c, f in enumerate(flips):
                s2 = sn.copy()
                s2[:, f] *= -1
                ref = be.to_numpy(m.log_psi(be.asarray(s2, dtype=be.real_dtype))) - lp
                assert np.allclose(lr[:, c], ref, atol=tol), (type(m).__name__, f)
        # per-chain proposals
        sites = np.stack([np.arange(len(sn)) % 9, (np.arange(len(sn)) * 5 + 1) % 9], 1)
        sites[sites[:, 0] == sites[:, 1], 1] = (sites[sites[:, 0] == sites[:, 1], 1] + 1) % 9
        dlog, dth = m.propose(s, m.theta(s), be.asarray(sites))
        s2 = sn.copy()
        np.put_along_axis(s2, sites, -np.take_along_axis(sn, sites, 1), 1)
        s2b = be.asarray(s2, dtype=be.real_dtype)
        ref = be.to_numpy(m.log_psi(s2b)) - lp
        assert np.allclose(be.to_numpy(dlog), ref, atol=tol)
        assert np.allclose(be.to_numpy(m.theta(s) + dth), be.to_numpy(m.theta(s2b)), atol=tol * 10)


@pytest.mark.parametrize("cplx", [False, True])
def test_log_derivs_finite_difference(cplx):
    be = nqs.Backend("numpy", seed=1)
    lat = nqs.square(3)
    for m in _models(be, lat, cplx):
        s = be.asarray(all_configs(lat.N)[::31])
        O = m.log_derivs(s)
        p0 = m.get_flat().copy()
        h = 1e-6
        for k in np.random.default_rng(0).choice(m.n_params, 12, replace=False):
            e = np.zeros_like(p0)
            e[k] = h
            m.set_flat(p0 + e)
            up = m.log_psi(s)
            m.set_flat(p0 - e)
            dn = m.log_psi(s)
            m.set_flat(p0)
            # holomorphic: d/dp along the real direction equals d/dp
            assert np.allclose((up - dn) / (2 * h), O[:, k], atol=1e-6), (type(m).__name__, k)


@pytest.mark.parametrize("backend", BACKENDS)
def test_local_energy_vs_dense(backend):
    import warnings
    be = nqs.Backend(backend, seed=2)
    lat = nqs.Hypercubic((2, 4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Hs = [nqs.TFIM(lat, J=1.0, h=0.9, hz=0.3), nqs.Heisenberg(lat, J2=0.4, Delta=1.2)]
    tol = 1e-8 if backend == "numpy" else 1e-3
    for H in Hs:
        D = H.to_sparse().toarray()
        for m in _models(be, lat, True):
            allc = all_configs(lat.N)
            psi = np.exp(be.to_numpy(m.log_psi(be.asarray(allc, dtype=be.real_dtype))))
            s = allc[::5]
            el = be.to_numpy(nqs.local_energy(H, m, be.asarray(s, dtype=be.real_dtype)))
            idx = config_index(s)
            ref = (D[idx] @ psi) / psi[idx]
            assert np.allclose(el, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["gibbs", "flip", "exchange"])
def test_sampler_distribution(backend, kind):
    be = nqs.Backend(backend, seed=5)
    lat = nqs.chain(6)
    m = nqs.RBM(be, lat.N, alpha=1, scale=0.6)
    allc = all_configs(lat.N)
    lp = be.to_numpy(m.log_psi(be.asarray(allc, dtype=be.real_dtype)))
    if kind == "gibbs":
        smp = nqs.GibbsSampler(m, n_chains=4000, sweeps=2)
        mask = np.ones(len(allc), bool)
    else:
        smp = nqs.MetropolisSampler(m, n_chains=4000, move=kind, lattice=lat, sweeps=2)
        mask = np.ones(len(allc), bool) if kind == "flip" else allc.sum(1) == 0
    p = np.where(mask, np.exp(2 * (lp - lp.max())), 0)
    p /= p.sum()
    counts = np.zeros(len(allc))
    for _ in range(10):
        idx = config_index(be.to_numpy(smp.sample(4000)))
        np.add.at(counts, idx, 1)
    emp = counts / counts.sum()
    assert np.all(emp[~mask] == 0)
    assert 0.5 * np.abs(emp - p).sum() < 0.03     # total-variation distance


def test_backends_agree():
    if "mlx" not in BACKENDS:
        pytest.skip("mlx not installed")
    lat = nqs.square(3)
    H = nqs.TFIM(lat, h=2.0)
    a = nqs.Backend("numpy", seed=0)
    b = nqs.Backend("mlx", seed=0)
    ma = nqs.SymmetricRBM(a, lat, alpha=2, scale=0.2)
    mb = nqs.SymmetricRBM(b, lat, alpha=2)
    mb.load_state_dict(ma.state_dict())
    s = all_configs(9)[::3]
    ea = a.to_numpy(nqs.local_energy(H, ma, a.asarray(s)))
    eb = b.to_numpy(nqs.local_energy(H, mb, b.asarray(s, dtype=b.real_dtype)))
    assert np.allclose(ea, eb, rtol=1e-4, atol=1e-4)
