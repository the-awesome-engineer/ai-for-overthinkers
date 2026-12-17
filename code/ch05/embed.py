import numpy as np

R = np.array(
    [
        [5, 4, 5, 4, 1, 2, 1, 1],  # rows: listeners, columns: songs
        [4, 5, 4, 5, 2, 1, 1, 2],
        [1, 2, 1, 2, 5, 4, 5, 4],
        [2, 1, 2, 1, 4, 5, 4, 5],
        [3, 3, 4, 3, 3, 4, 3, 3],
        [5, 5, 4, 5, 1, 1, 2, 1],
    ],
    float,
)
hide = [(0, 2), (1, 6), (2, 0), (3, 5), (4, 1), (5, 4)]  # held out
M = np.ones_like(R)
for c in hide:
    M[c] = 0
rng = np.random.default_rng(0)
U = rng.normal(0, 0.3, (6, 2))  # two numbers per listener
V = rng.normal(0, 0.3, (8, 2))  # two numbers per song
for step in range(3000):
    E = (U @ V.T + 3 - R) * M  # error on the known cells
    dU = E @ V + 0.05 * U
    dV = E.T @ U + 0.05 * V
    U, V = U - 0.02 * dU, V - 0.02 * dV
print([round(float(U[a] @ V[b] + 3), 1) for a, b in hide])
