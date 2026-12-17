import numpy as np


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def top_p_sample(logits, p=0.9, T=1.0, rng=None):
    if not 0 < p <= 1 or T <= 0:
        raise ValueError("require 0 < p <= 1 and T > 0")
    logits = np.asarray(logits, dtype=float)
    rng = rng or np.random.default_rng()
    probs = softmax(logits / T)
    order = np.argsort(-probs)
    cum = np.cumsum(probs[order])
    keep = order[: np.searchsorted(cum, p) + 1]
    q = probs[keep] / probs[keep].sum()
    return rng.choice(keep, p=q)


if __name__ == "__main__":
    words = [" Paris", " the", " a", " located", " now", " Lyon"]
    logits = np.array([6.0, 3.8, 3.0, 2.5, 1.5, 0.5])  # made-up scores
    for T in (0.5, 1.0, 2.0):
        print(T, np.round(softmax(logits / T), 3))
    rng = np.random.default_rng(0)
    print([words[top_p_sample(logits, 0.9, 1.0, rng)] for _ in range(8)])
