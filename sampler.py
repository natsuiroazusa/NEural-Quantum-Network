import mlx.core as mx
import math

class GibbsSampler:
    def __init__(self, rbm, n_chains=None, seed=1):
        self.rbm = rbm
        # Default: run all chains in parallel
        self.n_chains = n_chains or 1

        # State: (n_chains, N) and (n_chains, M) instead of (N,) and (M,)
        self.sigma    = mx.where(
            mx.random.uniform(shape=(self.n_chains, rbm.N)) > 0.5,
            mx.ones((self.n_chains, rbm.N)),
           -mx.ones((self.n_chains, rbm.N)),
        )
        self.h_hidden = mx.where(
            mx.random.uniform(shape=(self.n_chains, rbm.M)) > 0.5,
            mx.ones((self.n_chains, rbm.M)),
           -mx.ones((self.n_chains, rbm.M)),
        )
        mx.eval(self.sigma, self.h_hidden)

    def _logistic(self, x):
        return 1.0 / (1.0 + mx.exp(-x))

    def step(self):
        rbm = self.rbm
        # (n_chains, N) @ (N, M) → (n_chains, M)
        theta    = self.sigma @ rbm.W + rbm.b
        prob_h1  = self._logistic(2.0 * theta)
        r        = mx.random.uniform(shape=(self.n_chains, rbm.M))
        self.h_hidden = mx.where(prob_h1 > r,
                                  mx.ones_like(r), -mx.ones_like(r))

        xi       = self.h_hidden @ rbm.W.T + rbm.a
        prob_s1  = self._logistic(2.0 * xi)
        r        = mx.random.uniform(shape=(self.n_chains, rbm.N))
        self.sigma = mx.where(prob_s1 > r,
                               mx.ones_like(r), -mx.ones_like(r))
        mx.eval(self.sigma, self.h_hidden)
        return self.sigma                       # (n_chains, N)

    def sample(self, n_samples, n_burn=100):
        for _ in range(n_burn):
            self.step()

        # Collect ceil(n_samples / n_chains) steps, then trim
        steps_needed = math.ceil(n_samples / self.n_chains)
        chunks = []
        for _ in range(steps_needed):
            chunks.append(self.step())          # each: (n_chains, N)

        configs = mx.concatenate(chunks, axis=0)[:n_samples]   # (n_samples, N)
        mx.eval(configs)
        return configs


