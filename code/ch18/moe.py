import numpy as np


def route(x, Wr, k):
    s = x @ Wr
    top = np.argsort(-s, axis=1)[:, :k]  # k best experts
    sel = np.take_along_axis(s, top, 1)
    g = np.exp(sel - sel.max(1, keepdims=True))
    return s, top, g / g.sum(1, keepdims=True)  # over the k


def moe(x, Wr, experts, k=2):  # experts: (W1, W2) pairs
    _, top, g = route(x, Wr, k)
    out = np.zeros_like(x)
    for e, (W1, W2) in enumerate(experts):
        rows, slot = np.where(top == e)  # who chose expert e
        if len(rows):
            h = np.maximum(x[rows] @ W1, 0)
            out[rows] += g[rows, slot, None] * (h @ W2)
    return out


def balance_loss(s, top, alpha=0.01):  # alpha * N * sum(f * P)
    N = s.shape[1]
    p = np.exp(s - s.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    f = np.bincount(top.ravel(), minlength=N) / top.size  # share of picks per expert
    return alpha * N * (f * p.mean(0)).sum()


if __name__ == "__main__":
    r = np.random.default_rng(0)
    d, T, N = 8, 20, 4
    x = r.normal(size=(T, d))
    Wr = r.normal(size=(d, N))
    ex = [(r.normal(size=(d, 16)), r.normal(size=(16, d))) for _ in range(N)]
    s, top, g = route(x, Wr, 2)
    ref = np.zeros_like(x)
    for t in range(T):  # the slow way: token by token
        for j in range(2):
            W1, W2 = ex[top[t, j]]
            ref[t] += g[t, j] * (np.maximum(x[t] @ W1, 0) @ W2)
    print("batched vs token by token:", np.abs(moe(x, Wr, ex) - ref).max())
