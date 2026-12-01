"""
Original experiment: 1D periodic TFIM at the critical point h = J = 1,
N = 50 spins, RBM with alpha = 2, block Gibbs sampling, SR.

Runs on the best available backend (CuPy > MLX/Metal > NumPy).  The
original script's eta = 0.02 corresponds to lr = 0.04 (see nqs/vmc.py).

For anything else use the CLI:   python -m nqs.cli --help
"""
from nqs.cli import main

if __name__ == "__main__":
    main([
        "--model", "tfim", "--lattice", "chain", "--L", "50",
        "--h", "1.0", "--J", "1.0",
        "--alpha", "2", "--samples", "1000", "--steps", "400",
        "--lr", "0.04", "--shift", "0.01", "--shift-end", "0.001",
        "--sampler", "gibbs",
    ])
