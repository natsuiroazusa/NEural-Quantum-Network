"""
2D benchmark: RBM-VMC with full SR vs exact diagonalisation.

    python run_2d.py              # L = 4, h = 3.04 (near the 2D critical point)
    python run_2d.py 5 3.04       # L = 5 (exact diagonalisation takes ~10 min)
"""

import sys
import statistics as st

from lattice2d import RBM2D, ed_exact_energy
from main import VMC

if __name__ == "__main__":
    L = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    h = float(sys.argv[2]) if len(sys.argv) > 2 else 3.04
    J = 1.0

    E_exact = ed_exact_energy(L, h, J)
    print(f"L = {L}, N = {L*L}, h = {h}, J = {J}   exact E/N = {E_exact:.6f}")

    rbm = RBM2D(L, alpha=2)
    vmc = VMC(rbm, h=h, J=J, n_samples=1000, eta=0.02, eps_start=0.01, eps_end=0.001)
    history = vmc.run(n_steps=400, print_every=50)

    last = [e for _, e in history[-50:]]
    E_vmc = st.mean(last)
    se = st.stdev(last) / len(last) ** 0.5
    print(f"VMC E/N (mean of last 50 steps) = {E_vmc:.6f} ± {se:.6f}")
    print(f"Relative error = {abs(E_vmc - E_exact) / abs(E_exact) * 100:.4f}%")
