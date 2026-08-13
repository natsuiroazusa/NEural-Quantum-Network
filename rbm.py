import mlx.core as mx

from typing import Tuple

class RBM:
    """
    Restricted Boltzmann Machine representing Ψ(σ) = sqrt(F_rbm(σ)).

    Attributes
    ----------
    N : int   — number of visible (physical spin) units
    M : int   — number of hidden units  (α = M/N is the hidden density)
    W : (N, M) float32 array  — visible-to-hidden weights
    a : (N,)  float32 array   — visible biases
    b : (M,)  float32 array   — hidden biases
    """

    def __init__(self, N: int, alpha: float = 1.5, seed: int = 0):
        """
        Parameters
        ----------
        N     : number of spins
        alpha : hidden unit density M/N  (paper uses α = 1–4)
        seed  : RNG seed for reproducibility
        """
        # MLX uses a global RNG state; set it here for reproducibility.
        mx.random.seed(seed)

        self.N = N
        self.M = max(1, int(alpha * N))

        # Small random initialisation — important for avoiding local minima.
        scale  = 0.1
        self.W = mx.random.normal(shape=(N, self.M))  * scale   # (N, M)
        self.a = mx.random.normal(shape=(N,))         * scale   # (N,)
        self.b = mx.random.normal(shape=(self.M,))    * scale   # (M,)
        mx.eval(self.W, self.a, self.b)

    # ------------------------------------------------------------------
    # Core computations
    # ------------------------------------------------------------------

    def _angles(self, sigma: mx.array) -> mx.array:
        """θⱼ(σ) = ∑ᵢ Wᵢⱼ σᵢ + bⱼ  —  shape (..., M)"""
        return sigma @ self.W + self.b              # broadcast over batch

    def log_psi(self, sigma: mx.array) -> mx.array:
        """
        ln Ψ(σ) = (1/2) ln F_rbm(σ)
               = (1/2)[∑ᵢ aᵢ σᵢ  +  ∑ⱼ ln 2cosh(θⱼ)]

        Parameters
        ----------
        sigma : (..., N)  spin configuration(s) with values ±1

        Returns
        -------
        (...,) float32 — log of wave-function amplitude
        """
        theta = self._angles(sigma)
        return 0.5 * (sigma @ self.a + mx.sum(mx.log(2 * mx.cosh(theta)), axis=-1))

    def psi_ratio(self, sigma: mx.array, flip_site: int) -> mx.array:
        """
        Ψ(σ')/Ψ(σ) for a single flip site. Kept for reference.
        Use local_energy_batch() for performance.
        """
        theta   = self._angles(sigma)
        sigma_k = sigma[flip_site]
        log_ratio = (
            -2.0 * self.a[flip_site] * sigma_k
            + mx.sum(
                mx.log(mx.cosh(theta - 2.0 * sigma_k * self.W[flip_site])
                       / mx.cosh(theta))
            )
        )
        return mx.exp(0.5 * log_ratio)

    # ------------------------------------------------------------------
    # Local energy  E_loc(σ) = ∑_σ' H_σσ' Ψ(σ')/Ψ(σ)
    # ------------------------------------------------------------------

    def local_energy_batch(
        self, configs: mx.array, h: float, J: float
    ) -> mx.array:
        """
        Vectorised local energy over a full batch of configs (Ns, N).

        Returns
        -------
        (Ns,) array of local energies
        """
        # Diagonal: -J ∑ᵢ σᵢ σᵢ₊₁  shape (Ns,)
        E_diag = -J * mx.sum(configs * mx.roll(configs, -1, axis=1), axis=1)

        # θ[s, j] = ∑ᵢ W[i,j] σ[s,i] + b[j]   shape (Ns, M)
        theta = configs @ self.W + self.b

        # new_theta[s, k, j] = θ[s,j] − 2 σ[s,k] W[k,j]   shape (Ns, N, M)
        new_theta = (
            theta[:, None, :]
            - 2.0 * configs[:, :, None] * self.W[None, :, :]
        )

        # log Ψ-ratio for every (sample, flip-site) pair   shape (Ns, N)
        log_ratios = (
            -2.0 * configs * self.a[None, :]
            + mx.sum(
                mx.log(mx.cosh(new_theta))
                - mx.log(mx.cosh(theta))[:, None, :],
                axis=2,
            )
        )

        E_offdiag = -h * mx.sum(mx.exp(0.5 * log_ratios), axis=1)   # (Ns,)
        return E_diag + E_offdiag

    # ------------------------------------------------------------------
    # Variational derivatives  D_k(σ) = ∂_pk ln Ψ(σ)
    # ------------------------------------------------------------------

    def grad_log_psi(
        self, configs: mx.array
    ) -> Tuple[mx.array, mx.array, mx.array]:
        """
        Variational derivatives of ln Ψ w.r.t. all parameters.
        Accepts a batch (Ns, N) and returns batched derivatives.

        From eqs. (2.25–2.27):
          ∂_{aᵢ} ln Ψ = (1/2) σᵢ
          ∂_{bⱼ} ln Ψ = (1/2) tanh(θⱼ)
          ∂_{Wᵢⱼ} ln Ψ = (1/2) σᵢ tanh(θⱼ)

        Returns
        -------
        dW : (Ns, N, M)
        da : (Ns, N)
        db : (Ns, M)
        """
        theta      = self._angles(configs)                              # (Ns, M)
        tanh_theta = mx.tanh(theta)                                     # (Ns, M)
        da = 0.5 * configs                                              # (Ns, N)
        db = 0.5 * tanh_theta                                           # (Ns, M)
        dW = 0.5 * configs[:, :, None] * tanh_theta[:, None, :]        # (Ns, N, M)
        return dW, da, db

