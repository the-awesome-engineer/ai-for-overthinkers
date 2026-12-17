import numpy as np


def rope(x, pos, base=10000.0):
    x = np.asarray(x, dtype=float)
    pos = np.asarray(pos, dtype=float)
    n, d = x.shape
    if d % 2 or pos.shape != (n,) or base <= 0:
        raise ValueError("even width, one position per row, positive base")
    theta = base ** (-np.arange(0, d, 2) / d)
    ang = pos[:, None] * theta[None, :]
    c, s = np.cos(ang), np.sin(ang)
    out = np.empty_like(x)
    out[:, 0::2] = x[:, 0::2] * c - x[:, 1::2] * s
    out[:, 1::2] = x[:, 0::2] * s + x[:, 1::2] * c
    return out


# the same query and key at every position: only the distance can matter
q = np.tile([1.0, 0.0, 1.0, 0.0], (40, 1))
k = np.tile([1.0, 0.5, 0.0, 1.0], (40, 1))
S = rope(q, np.arange(40.0)) @ rope(k, np.arange(40.0)).T
print(round(S[5, 2], 4), round(S[25, 22], 4), round(S[35, 32], 4))
