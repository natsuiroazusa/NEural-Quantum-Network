# NEural-Quantum-Network

Restricted-Boltzmann-machine **neural quantum states** optimised with
**variational Monte Carlo + stochastic reconfiguration (SR)**, running on
NumPy (CPU), **CuPy** (NVIDIA GPU) or **MLX** (Apple Silicon) from the same code.

## Install

```bash
pip install -r requirements.txt          # numpy + scipy
pip install cupy-cuda12x                 # optional: NVIDIA GPU
pip install mlx                          # optional: Apple Silicon
pip install pytest && pytest             # run the test suite
```

The backend is picked automatically (CuPy if a CUDA device is visible, then
MLX/Metal, then NumPy) or forced with `--backend`.  Defaults: float64 on
NumPy, float32 on CuPy/MLX (`--dtype float64` to override; MLX supports
float64 only on its CPU device).

## Quick start

```bash
python main.py                                   # original run: 50-site critical TFIM chain

python -m nqs.cli --help                         # everything else
python -m nqs.cli --model tfim --lattice square --L 4 --h 3.044 --symmetric --ed
python -m nqs.cli --model heisenberg --lattice square --L 4 --symmetric --alpha 2 --ed
python -m nqs.cli --model heisenberg --lattice square --L 4 --J2 0.5 --symmetric --alpha 4 --complex --ed
python -m nqs.cli --model tfim --lattice cubic --L 4 --h 5.16 --symmetric --backend cupy --out runs/cubic4
```

`--out DIR` writes `history.json` (all step statistics + observables) and
`params.npz` (reload with `--load DIR/params.npz`).

## What it covers

| Area | Options |
|---|---|
| Lattices | chain / square / cubic (any `L`, per-axis sizes, PBC or OBC), triangular, any custom bond list (`nqs.Graph`) |
| Hamiltonians | TFIM with longitudinal field `-J Σ σᶻσᶻ - h Σ σˣ - h_z Σ σᶻ`; XXZ / Heisenberg / J1–J2 `J1 Σ⟨ij⟩ (σˣσˣ+σʸσʸ+Δσᶻσᶻ) + J2 Σ⟨⟨ij⟩⟩ (…)` (Pauli convention, ×¼ for spin-½ S) |
| Sign structure | Marshall sign rule applied automatically on bipartite lattices; `--complex` RBM for non-stoquastic models (frustration, J2 ≠ 0) |
| Ansatz | dense `RBM` (α = M/N), translation-invariant `SymmetricRBM` (α filters, ~αN parameters), real or complex |
| Sampling | block Gibbs (real RBM), Metropolis single-flip, Metropolis nearest-neighbour **exchange** (fixed total Sᶻ), exact enumeration (tests) |
| SR solvers | `dense` (P×P), `minsr` (Ns×Ns, exact, cheaper when Ns < P), `cg` (matrix-free); `auto` picks; diagonal-shift schedule; update-norm clipping |
| Exact references | Jordan–Wigner (1D TFIM), sparse Lanczos ED for any model up to ~22 sites |
| Observables | E/N, energy variance, V-score, ⟨mᶻ⟩, ⟨\|mᶻ\|⟩, ⟨(mᶻ)²⟩, staggered magnetisation, n.n. ⟨σᶻσᶻ⟩, ⟨σˣ⟩, ⟨σᶻ₀σᶻᵣ⟩ maps, structure factor S(q) |

## Layout

```
nqs/backend.py      NumPy / CuPy / MLX abstraction (RNG, solves, stable log cosh)
nqs/lattice.py      Hypercubic, Triangular, Graph; bonds, next-nearest bonds, translations
nqs/hamiltonian.py  TFIM, Heisenberg (XXZ, J1-J2, Marshall); one interface for VMC and ED
nqs/models.py       RBM, SymmetricRBM (real/complex), ratios, Metropolis proposals, log-derivatives
nqs/samplers.py     Gibbs, Metropolis (flip / exchange), Exact
nqs/vmc.py          local energy, SR (dense / minSR / CG), training loop
nqs/observables.py  measurements, correlations, structure factor
nqs/exact.py        Jordan-Wigner, sparse ED
nqs/cli.py          command-line driver
benchmarks/         VMC vs exact across models (results_*.md)
tests/              correctness tests against independent references
```

## Conventions and notes

* `ln Ψ(σ) = ½[Σ aᵢσᵢ + Σⱼ ln cosh θⱼ]`, `θ = σW + b` (as in the original
  code), so `|Ψ|² = F_rbm` and block Gibbs sampling is exact for real
  parameters.  `ln cosh` is evaluated in an overflow-free form.
* Update rule `p ← p − lr (S + ε)⁻¹ F` with `F = ⟨O*E⟩ − ⟨O*⟩⟨E⟩`.  The
  original code used `g = 2F`, so its `eta` equals `lr/2` here.
* The Marshall rotation flips the sign of σˣ, σʸ on sublattice B; σᶻ
  observables are unaffected.
* Error bars are naive standard errors (they ignore Markov-chain autocorrelation).
* The CuPy path uses the same code as NumPy (CuPy mirrors the NumPy API) but
  has not yet been run on a CUDA device in CI — please report any issue.

## Tests

`pytest` checks every fast path against an independent slow one: the sparse
Hamiltonians vs explicit Kronecker products of Pauli matrices; RBM amplitude
ratios and Metropolis proposals vs direct `log Ψ` differences; analytic
log-derivatives vs finite differences (real and complex); local energies vs
`(HΨ)(σ)/Ψ(σ)` with the dense H; every sampler's histogram vs exact |Ψ|²; JW
vs ED; NumPy vs MLX; the three SR solvers vs each other; and short
optimisations vs ED.

## Benchmarks

See [`benchmarks/results_numpy.md`](benchmarks/results_numpy.md)
(`python benchmarks/benchmark.py` to regenerate on your hardware).

## Possible next steps

* Lattice point-group symmetries (rotations/reflections) and momentum/spin-parity projection
* Deeper ansätze (multi-layer, CNN, Jastrow + RBM) — easiest via JAX autodiff
* Real-time dynamics with time-dependent VMC (t-VMC) — the SR machinery is already here
* Autocorrelation-aware error bars (binning, R-hat across chains)
* Multi-GPU sample parallelism
