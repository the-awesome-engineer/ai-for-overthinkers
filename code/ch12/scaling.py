"""Chapter 12: sizing a training run. C = 6 N D and the Chinchilla parametric loss fit (Hoffmann et al. 2022, Appendix D.2)."""

import numpy as np

E0, A, B, ALPHA, BETA = 1.69, 406.4, 410.7, 0.34, 0.28


def loss(N, D):
    return E0 + A / N**ALPHA + B / D**BETA


def flops(N, D):
    return 6 * N * D


def optimal_N(C, tpp=20):
    return (C / (6 * tpp)) ** 0.5  # D = tpp * N, so C = 6 * tpp * N^2


def best_N_for_budget(C):  # minimise the fitted loss over N at fixed C
    Ns = np.logspace(8, 12.5, 4000)
    L = loss(Ns, C / (6 * Ns))
    return Ns[L.argmin()]


def gpu_hours(C, peak=989e12, mfu=0.40):
    return C / (peak * mfu) / 3600


if __name__ == "__main__":
    C = 5.76e23
    print("N for 20 tok/param:", optimal_N(C) / 1e9, "B")
    print("fit-minimising N:", best_N_for_budget(C) / 1e9, "B")
    print("loss Chinchilla, Gopher:", loss(70e9, 1.4e12), loss(280e9, 300e9))
