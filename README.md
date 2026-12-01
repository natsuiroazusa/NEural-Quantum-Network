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

## Results and limitations

Full table: [`benchmarks/results_numpy.md`](benchmarks/results_numpy.md) (`python benchmarks/benchmark.py` to regenerate). All runs use 400 SR steps and 1000 samples per step; one seed each.

| Case | Exact E/N | Relative error |
|---|---|---|
| TFIM chain, 20 sites, critical | −1.27455 | 0.004% |
| TFIM square 4×4, critical | −3.25377 | 0.0004% |
| TFIM square 5×5, h = 3.04 (critical) | −3.24033 | 0.0001% |
| TFIM cubic 3×3×2 | −5.15018 | < 0.0001% |
| Heisenberg chain, 16 sites | −1.78557 | 0.002% |
| Heisenberg square 4×4 | −2.80712 | 0.13% |
| J1–J2 square 4×4, J2 = 0.5, real RBM | −2.11448 | 1.4% |
| J1–J2 square 4×4, J2 = 0.5, complex RBM | −2.11448 | 1.9% |

The 5×5 row is outside the built-in exact diagonalization (about 22 sites). Its reference comes from a separate matrix-free Lanczos run over all 2²⁵ states; the VMC run is
`python -m nqs.cli --model tfim --lattice square --L 5 --h 3.04 --symmetric` (−3.240325 ± 0.000013).

What the numbers say:

* **Unfrustrated models are essentially solved at these sizes.** For the TFIM in 1D, 2D and 3D the error stays below 0.005%, and it does not grow from 4×4 to 5×5.
* **Frustration is the real limit.** In the J1–J2 model at J2 = 0.5 the Marshall sign rule no longer gives the ground state's signs, and the error rises to about 1.4%. A complex RBM, which can learn the signs, did not do better within this step budget. This is the known sign-structure problem for neural quantum states.
* **Diagonal SR is not a safe shortcut.** An earlier version approximated the SR matrix by its diagonal to save memory. In the ordered phase some parameter variances went to zero and every chain collapsed onto one configuration. The full SR solvers here (dense, minSR, matrix-free CG) avoid this.

## Possible next steps

* Lattice point-group symmetries (rotations/reflections) and momentum/spin-parity projection
* Deeper ansätze (multi-layer, CNN, Jastrow + RBM) — easiest via JAX autodiff
* Real-time dynamics with time-dependent VMC (t-VMC) — the SR machinery is already here
* Autocorrelation-aware error bars (binning, R-hat across chains)
* Multi-GPU sample parallelism
