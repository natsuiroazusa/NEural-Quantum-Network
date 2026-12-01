# NEural-Quantum-Network

A small variational Monte Carlo (VMC) solver that uses a restricted Boltzmann machine (RBM) as the wavefunction ansatz for the transverse-field Ising model, in 1D and on 2D square lattices. It is written in [MLX](https://github.com/ml-explore/mlx) and checked against the model's exact solution.

## The model

The Hamiltonian is the periodic transverse-field Ising chain

```
H = -J Σᵢ σᶻᵢ σᶻᵢ₊₁  -  h Σᵢ σˣᵢ
```

The quantum phase transition is at h = J, which is the hardest point for a variational method and the default in `main.py`.

`lattice2d.py` puts the same model on an L×L square lattice with periodic boundaries, where the transition is at h/J ≈ 3.04. Only the ZZ term changes; the RBM, sampler and optimiser are reused as they are.

## Method

- **Ansatz.** Ψ(σ) = √F(σ), where F is the RBM's marginal over hidden units. The RBM has N visible spins and M = αN hidden units. Since the model is stoquastic, the ground state can be taken real and positive.
- **Sampling.** Block Gibbs sampling through the hidden layer. Because |Ψ|² = F, this samples the target distribution directly, with no Metropolis rejection step. Many chains run in parallel.
- **Local energy.** For every sample and every single-spin flip, Ψ(σ′)/Ψ(σ) is computed in one vectorised pass.
- **Optimisation.** Stochastic reconfiguration (SR). Each step solves (S + εI) δ = g, where S is the quantum geometric tensor. The solve uses conjugate gradient with a matrix-free S·v, so S is never formed. ε decays linearly during training.
- **Benchmark.** In 1D, the exact ground-state energy from the Jordan–Wigner solution, so large chains can be checked without exact diagonalization. In 2D, matrix-free Lanczos exact diagonalization, feasible up to 5×5 (2²⁵ ≈ 33.5 million states, about 4 GB of RAM).

## Files

| File | Contents |
| --- | --- |
| `rbm.py` | RBM wavefunction: log Ψ, local energies, log-derivatives |
| `sampler.py` | Parallel block Gibbs sampler |
| `main.py` | VMC with stochastic reconfiguration, and the benchmark run |
| `exact.py` | Jordan–Wigner exact energy and the conjugate-gradient solver |
| `lattice2d.py` | 2D square-lattice local energy and exact diagonalization |
| `run_2d.py` | 2D benchmark against exact diagonalization |

## Running it

Requires Python 3, MLX, NumPy and SciPy. MLX runs on the GPU on Apple Silicon and on the CPU elsewhere.

```
pip install -r requirements.txt
python main.py
```

The default run uses N = 50, α = 2, h = J = 1, 1000 samples per step and 400 SR steps. It prints the energy per site during training and compares the final value with the exact result.

For 2D:

```
python run_2d.py            # 4×4 lattice at h = 3.04
python run_2d.py 5 3.04     # 5×5 lattice (exact diagonalization takes ~10 min)
```

## Results

Energy per site compared with the exact value. All runs use α = 2, 1000 samples per step and 400 SR steps; the VMC value is the mean of the last 50 steps (± standard error of that mean). One random seed per row.

| Lattice | h/J | Exact E/N | VMC E/N | Relative error |
| --- | --- | --- | --- | --- |
| 1D, N = 50 | 1.0 (critical) | −1.27345 | −1.27255 ± 0.00005 | 0.07% |
| 2D, 3×3 | 3.04 (critical) | −3.27994 | −3.27991 ± 0.00002 | 0.001% |
| 2D, 4×4 | 3.04 (critical) | −3.25028 | −3.25021 ± 0.00003 | 0.002% |
| 2D, 5×5 | 3.04 (critical) | −3.24033 | −3.24028 ± 0.00002 | 0.0015% |
| 2D, 4×4 | 2.0 (ordered) | −2.51189 | −2.51180 ± 0.00004 | 0.004% |

Up to 5×5 the error does not grow with lattice size. The 1D chain has the largest error, and its energy was still falling at step 400, so a longer run would likely reduce it. These runs were done on a CPU.

An earlier version used a diagonal approximation of the SR matrix to save memory. In the ordered phase it became unstable: the variance of some parameters went to zero and every chain collapsed onto the same configuration. The full SR used here, with a matrix-free conjugate-gradient solve, avoids this without needing the S matrix in memory.

## Next steps

- Lattices beyond exact diagonalization (2D larger than 5×5, and 3D), benchmarked against published quantum Monte Carlo energies.
- Models beyond the Ising chain, including continuous-variable systems.

## Reference

G. Carleo and M. Troyer, "Solving the quantum many-body problem with artificial neural networks," *Science* 355, 602 (2017).
