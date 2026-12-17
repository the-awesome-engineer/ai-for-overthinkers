import sys

sys.path.insert(0, "code/ch08")
import numpy as np
from attention import attention


def rmsnorm(x, g):
    return g * x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-6)


def block(x, p):
    h = rmsnorm(x, p["g1"])
    q, k, v = h @ p["Wq"], h @ p["Wk"], h @ p["Wv"]
    x = x + attention(q, k, v, True)[0] @ p["Wo"]
    h = rmsnorm(x, p["g2"])
    g, u = h @ p["Wg"], h @ p["Wu"]
    return x + (g / (1 + np.exp(-g)) * u) @ p["Wd"]


def model(tokens, E, layers, gf):
    x = E[tokens]
    for p in layers:
        x = block(x, p)
    return rmsnorm(x, gf) @ E.T


def init(d, hidden, L, vocab, seed=0):
    r = np.random.default_rng(seed)
    w = lambda a, b: r.normal(size=(a, b)) / np.sqrt(a)
    layers = [
        dict(
            g1=np.ones(d),
            g2=np.ones(d),
            Wq=w(d, d),
            Wk=w(d, d),
            Wv=w(d, d),
            Wo=w(d, d),
            Wg=w(d, hidden),
            Wu=w(d, hidden),
            Wd=w(hidden, d),
        )
        for _ in range(L)
    ]
    return r.normal(size=(vocab, d)), layers, np.ones(d)
