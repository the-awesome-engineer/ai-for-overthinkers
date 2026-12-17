"""Chapter 27: exact search versus an inverted-file (IVF) index on toy clustered vectors (made-up data)."""

import numpy as np


def make_data(n=20000, d=64, k=100, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((k, d)) * 0.7
    return (c[rng.integers(0, k, n)] + rng.standard_normal((n, d))).astype(
        np.float32
    ), rng


def kmeans(x, k, iters=8, seed=1):
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        a = ((x**2).sum(1)[:, None] - 2 * x @ c.T + (c**2).sum(1)[None]).argmin(1)
        for j in range(k):
            if (a == j).any():
                c[j] = x[a == j].mean(0)
    return c, a


def exact(x, q, topk=10):
    return np.argsort(((x - q) ** 2).sum(1))[:topk]


def ivf(
    x, c, a, q, nprobe, topk=10
):  # scan only the nprobe lists whose centroid is nearest the query
    cand = np.where(np.isin(a, np.argsort(((c - q) ** 2).sum(1))[:nprobe]))[0]
    return cand[np.argsort(((x[cand] - q) ** 2).sum(1))[:topk]], len(cand)


if __name__ == "__main__":
    x, rng = make_data()
    c, a = kmeans(x, 100)
    qs = x[rng.choice(len(x), 200)] + 0.5 * rng.standard_normal((200, 64)).astype(
        np.float32
    )
    for p in (1, 2, 4, 8, 16):
        rec, frac = [], []
        for q in qs:
            got, n = ivf(x, c, a, q, p)
            rec.append(len(set(got) & set(exact(x, q))) / 10)
            frac.append(n / len(x))
        print(p, round(np.mean(rec), 2), round(np.mean(frac), 3))
