import math

import mlx.core as mx

from typing import Tuple
from rbm import RBM
from sampler import GibbsSampler
from side_branch import _cg, jw_exact_energy

class VMC:
    """
    VMC optimiser with Stochastic Reconfiguration (SR).

    SR preconditions the gradient by the quantum geometric tensor S:

      S_{kk'} = ⟨D_k D_k'⟩ − ⟨D_k⟩⟨D_k'⟩

    and solves  S · δp = g  at each step instead of using g directly.

    Regularisation:  S → S + ε·I  (ε decays from eps_start to eps_end)
    """

    def __init__(
        self,
        rbm:       RBM,
        h:         float = 1.0,
        J:         float = 1.0,
        n_samples: int   = 500,
        eta:       float = 0.05,
        eps_start: float = 0.01,
        eps_end:   float = 0.001,
    ):
        self.rbm       = rbm
        self.h_field   = h
        self.J         = J
        self.n_samples = n_samples
        self.eta       = eta
        self.eps_start = eps_start
        self.eps_end   = eps_end
        self.sampler = GibbsSampler(rbm, n_chains=n_samples)

    def _flatten_grads(
        self, dW: mx.array, da: mx.array, db: mx.array
    ) -> mx.array:
        """Flatten (Ns, N, M), (Ns, N), (Ns, M) → (Ns, n_params)."""
        Ns = dW.shape[0]
        return mx.concatenate([dW.reshape(Ns, -1), da, db], axis=1)

    def _unflatten_update(self, delta: mx.array, rbm: RBM) -> None:
        """
        Split flat (n_params,) update back into W, a, b and apply.

        MLX note: we use functional updates (rbm.X = rbm.X - ...) rather
        than in-place subtraction, followed by mx.eval() to materialise
        the new parameter tensors before the next forward pass.
        """
        NM     = rbm.N * rbm.M
        dW     = delta[:NM].reshape(rbm.N, rbm.M)
        da     = delta[NM : NM + rbm.N]
        db     = delta[NM + rbm.N :]
        rbm.W  = rbm.W - self.eta * dW
        rbm.a  = rbm.a - self.eta * da
        rbm.b  = rbm.b - self.eta * db
        mx.eval(rbm.W, rbm.a, rbm.b)

    def step(self, eps: float) -> float:
        """
        One SR optimisation step.

        Parameters
        ----------
        eps : regularisation added to diagonal of S this step

        Returns
        -------
        float — estimated energy ⟨H⟩/N (per site)
        """
        rbm     = self.rbm
        configs = self.sampler.sample(self.n_samples, n_burn=50)
        N_s     = self.n_samples

        E_loc_arr              = rbm.local_energy_batch(configs, self.h_field, self.J)
        dW_arr, da_arr, db_arr = rbm.grad_log_psi(configs)
        mx.eval(E_loc_arr, dW_arr, da_arr, db_arr)

        E_mean  = E_loc_arr.mean()

        # Raw gradient g_k = 2(⟨E D_k⟩ − ⟨E⟩⟨D_k⟩)
        gW = 2.0 * (
            mx.einsum("i,ijk->jk", E_loc_arr, dW_arr) / N_s
            - E_mean * dW_arr.mean(axis=0)
        )
        ga = 2.0 * (
            mx.einsum("i,ij->j", E_loc_arr, da_arr) / N_s
            - E_mean * da_arr.mean(axis=0)
        )
        gb = 2.0 * (
            mx.einsum("i,ij->j", E_loc_arr, db_arr) / N_s
            - E_mean * db_arr.mean(axis=0)
        )
        g_flat = mx.concatenate([gW.reshape(-1), ga, gb])      # (n_params,)

        # Build S from flattened derivatives  O_k[s] = D_k(σ_s)
        O          = self._flatten_grads(dW_arr, da_arr, db_arr)   # (Ns, n_params)
        O_mean     = O.mean(axis=0)                                  # (n_params,)
        O_centered = O - O_mean                                      # (Ns, n_params)

        n_params   = g_flat.shape[0]
        mx.eval(g_flat, O_centered)    # materialise before entering CG loop

        def S_matvec(v: mx.array) -> mx.array:
            """Matrix-free S @ v using the centred derivative matrix."""
            return (O_centered.T @ (O_centered @ v)) / N_s + eps * v

        delta, info = _cg(S_matvec, g_flat, tol=1e-5, max_iter=2 * n_params)

        if info > 0:
            print(f"  Warning: CG did not converge after {info} iterations")

        self._unflatten_update(delta, rbm)

        return (E_mean / rbm.N).item()

    def run(self, n_steps: int = 300, print_every: int = 50) -> list:
        """
        Run the full VMC+SR optimisation.

        Returns
        -------
        list of (step, energy_per_site) tuples
        """
        history = []
        print(f"{'Step':>6}  {'E/N':>10}  {'σ(E)':>10}")
        print("-" * 32)

        for t in range(1, n_steps + 1):
            # ε decays linearly from eps_start → eps_end over all steps
            eps = self.eps_start + (self.eps_end - self.eps_start) * (
                (t - 1) / max(n_steps - 1, 1)
            )

            # Measurement batch (advances chain, improves mixing)
            meas_configs = self.sampler.sample(self.n_samples, n_burn=5)
            E_loc_meas   = self.rbm.local_energy_batch(
                meas_configs, self.h_field, self.J
            )
            mx.eval(E_loc_meas)
            # .item() extracts a Python float from the scalar MLX array
            E_mean = (E_loc_meas.mean() / self.rbm.N).item()
            E_err  = (
                E_loc_meas.std() / (math.sqrt(self.n_samples) * self.rbm.N)
            ).item()

            # SR gradient step on a fresh independent batch
            self.step(eps)

            history.append((t, E_mean))
            if t % print_every == 0 or t == 1:
                print(f"{t:>6}  {E_mean:>10.5f}  {E_err:>10.5f}")

        return history


if __name__ == "__main__":
    import time

    # -----------------------------------------------------------------------
    # Hyperparameters
    # -----------------------------------------------------------------------
    N       = 50        # number of spins
    alpha   = 2         # hidden density M/N
    h_field = 1.0       # transverse field (phase transition at h=J)
    J_field = 1.0       # Ising coupling
    n_steps = 400       # optimisation steps
    n_samp  = 1000      # MC samples per step
    eta     = 0.02      # learning rate
    # -----------------------------------------------------------------------

    print("=" * 50)
    print(f"NQS-RBM  |  N={N}, α={alpha}, h={h_field}, J={J_field}")
    print("=" * 50)

    # Exact reference via Jordan-Wigner
    E_exact = jw_exact_energy(N, h_field, J_field) / N
    print(f"JW exact  E/N = {E_exact:.8f}\n")

    # Build RBM and run VMC
    rbm = RBM(N=N, alpha=alpha)
    vmc = VMC(
        rbm, h=h_field, J=J_field, n_samples=n_samp, eta=eta,
        eps_start=0.01, eps_end=0.001,
    )

    t0      = time.time()
    history = vmc.run(n_steps=n_steps, print_every=50)
    elapsed = time.time() - t0

    final_E = history[-1][1]
    rel_err = abs(final_E - E_exact) / abs(E_exact) * 100
    print(f"\nFinal VMC E/N  = {final_E:.6f}")
    print(f"JW exact  E/N  = {E_exact:.6f}")
    print(f"Relative error = {rel_err:.4f}%")
    print(f"Wall time: {elapsed:.1f}s")