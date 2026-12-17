"""Chapter 31: a sparse autoencoder on a toy problem (3 sparse features stored in 2 dimensions), and integrated gradients on a product."""

import numpy as np

D = np.array(
    [
        [np.cos(a), np.sin(a)]
        for a in (np.pi / 2, np.pi / 2 + 2 * np.pi / 3, np.pi / 2 + 4 * np.pi / 3)
    ]
)  # 3 feature directions in 2-D


def toy_data(n=20000, p=0.1, seed=0):
    rng = np.random.default_rng(seed)
    f = (rng.random((n, 3)) < p) * rng.uniform(0.5, 1.5, (n, 3))
    return f, f @ D


LAM = 0.02


def sae_forward(x, We, be, Wd, bd):
    f = np.maximum(0, (x - bd) @ We + be)
    xh = f @ Wd + bd
    reconstruction = ((xh - x) ** 2).sum(1).mean()
    sparsity = LAM * np.abs(f).sum(1).mean()
    return f, xh, reconstruction + sparsity


def train(x, k=3, steps=4000, lr=0.05, seed=1):
    rng = np.random.default_rng(seed)
    We = rng.standard_normal((2, k)) * 0.5
    Wd = rng.standard_normal((k, 2)) * 0.5
    be = np.zeros(k)
    bd = np.zeros(2)
    for _ in range(steps):
        b = x[rng.choice(len(x), 256)]
        pre = (b - bd) @ We + be
        f = np.maximum(0, pre)
        xh = f @ Wd + bd
        e = (xh - b) / len(b)
        gf = (2 * e @ Wd.T + LAM * np.sign(f) / len(b)) * (pre > 0)
        Wd -= lr * 2 * f.T @ e
        bd -= lr * 2 * e.sum(0)
        We -= lr * (b - bd).T @ gf
        be -= lr * gf.sum(0)
        Wd /= np.maximum(
            1, np.linalg.norm(Wd, axis=1, keepdims=True)
        )  # keep decoder directions at most unit length
    return We, be, Wd, bd


def integrated_gradients(
    grad, x, base, steps=1000
):  # straight-line path from the baseline to x
    a = (np.arange(steps) + 0.5) / steps
    return (x - base) * np.mean([grad(base + t * (x - base)) for t in a], axis=0)


if __name__ == "__main__":
    f, x = toy_data()
    We, be, Wd, bd = train(x)
    cos = np.abs(Wd @ D.T) / np.linalg.norm(Wd, axis=1, keepdims=True)
    print(
        np.round(cos, 2),
        np.round(sae_forward(x[:2000], We, be, Wd, bd)[2], 4),
        round(float((f > 0).mean()), 3),
    )
    print(
        integrated_gradients(
            lambda v: np.array([v[1], v[0]]), np.array([2.0, 3.0]), np.zeros(2)
        )
    )
