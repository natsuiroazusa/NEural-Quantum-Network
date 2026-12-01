# NEural-Quantum-Network

A small variational Monte Carlo (VMC) solver that uses a restricted Boltzmann machine (RBM) as the wavefunction ansatz for the 1D transverse-field Ising model. It is written in [MLX](https://github.com/ml-explore/mlx) and checked against the model's exact solution.

## The model

The Hamiltonian is the periodic transverse-field Ising chain

```
H = -J Σᵢ σᶻᵢ σᶻᵢ₊₁  -  h Σᵢ σˣᵢ
```

The quantum phase transition is at h = J, which is the hardest point for a variational method and the default in `main.py`.

## Method

- **Ansatz.** Ψ(σ) = √F(σ), where F is the RBM's marginal over hidden units. The RBM has N visible spins and M = αN hidden units. Since the model is stoquastic, the ground state can be taken real and positive.
- **Sampling.** Block Gibbs sampling through the hidden layer. Because |Ψ|² = F, this samples the target distribution directly, with no Metropolis rejection step. Many chains run in parallel.
- **Local energy.** For every sample and every single-spin flip, Ψ(σ′)/Ψ(σ) is computed in one vectorised pass.
- **Optimisation.** Stochastic reconfiguration (SR). Each step solves (S + εI) δ = g, where S is the quantum geometric tensor. The solve uses conjugate gradient with a matrix-free S·v, so S is never formed. ε decays linearly during training.
- **Benchmark.** The exact ground-state energy from the Jordan–Wigner solution, so large chains can be checked without exact diagonalization.

## Files

| File | Contents |
| --- | --- |
| `rbm.py` | RBM wavefunction: log Ψ, local energies, log-derivatives |
| `sampler.py` | Parallel block Gibbs sampler |
| `main.py` | VMC with stochastic reconfiguration, and the benchmark run |
| `exact.py` | Jordan–Wigner exact energy and the conjugate-gradient solver |

## Running it

Requires Python 3 and MLX. MLX runs on the GPU on Apple Silicon and on the CPU elsewhere.

```
pip install -r requirements.txt
python main.py
```

The default run uses N = 50, α = 2, h = J = 1, 1000 samples per step and 400 SR steps. It prints the energy per site during training and compares the final value with the exact result.

## Results

Energy per site at the critical point h = J = 1, compared with the exact Jordan–Wigner value. The VMC value is the mean of the last 50 of 400 SR steps (± standard error of that mean).

| N | α | Samples/step | Exact E/N | VMC E/N | Relative error |
| --- | --- | --- | --- | --- | --- |
| 50 | 2 | 1000 | −1.27345 | −1.27255 ± 0.00005 | 0.07% |

The VMC energy sits above the exact value, as a variational estimate should. The run took about 74 minutes on a CPU; it is much faster on an Apple Silicon GPU.

## Next steps

- 2D and 3D lattices.
- Models beyond the Ising chain, including continuous-variable systems.

## Reference

G. Carleo and M. Troyer, "Solving the quantum many-body problem with artificial neural networks," *Science* 355, 602 (2017).
