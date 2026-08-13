import mlx.core as mx
import math

from typing import Optional, Tuple
    
def jw_exact_energy(N: int, h: float, J: float) -> float:
    
        k   = 2 * math.pi * (mx.arange(N) + 0.5) / N
        eps = 2.0 * mx.sqrt(h**2 + J**2 + 2 * h * J * mx.cos(k))
        
        return (-0.5 * mx.sum(eps)).item()

def _cg(
        A_matvec,
        b: mx.array,
        tol: float = 1e-5,
        max_iter: Optional[int] = None,
    ) -> Tuple[mx.array, int]:
        
        n = b.shape[0]
        if max_iter is None:
            max_iter = 10 * n

        x = mx.zeros_like(b)
        r = b - A_matvec(x)
        p = mx.array(r)
        rsold = mx.sum(r * r)
        mx.eval(rsold)

        for i in range(max_iter):
            Ap     = A_matvec(p)
            alpha  = rsold / (mx.sum(p * Ap) + 1e-30)
            x      = x + alpha * p
            r      = r - alpha * Ap
            rsnew  = mx.sum(r * r)
            mx.eval(rsnew)                          # needed for the Python-level check
            if math.sqrt(rsnew.item()) < tol:
                return x, 0
            p      = r + (rsnew / rsold) * p
            rsold  = rsnew

        return x, max_iter