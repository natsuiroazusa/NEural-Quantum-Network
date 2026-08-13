import mlx.core as mx


class local_energy:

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
    