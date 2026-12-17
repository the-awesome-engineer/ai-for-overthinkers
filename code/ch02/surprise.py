import numpy as np


def softmax(z, temperature=1.0):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    z = np.asarray(z, dtype=float) / temperature
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def cross_entropy(p, q):
    p, q = np.asarray(p), np.asarray(q)
    support = p > 0
    if np.any(q[support] == 0):
        return np.inf
    return -np.sum(p[support] * np.log2(q[support]))  # bits


print(softmax([2.0, 1.0, 0.1]).round(3))
p = np.array([0.5, 0.25, 0.25])  # reality
q = np.array([0.25, 0.25, 0.5])  # the model's guess
h, ce = cross_entropy(p, p), cross_entropy(p, q)
print(f"entropy {h:.2f}, cross-entropy {ce:.2f}")
print(f"perplexity {2**h:.2f} and {2**ce:.2f}")
