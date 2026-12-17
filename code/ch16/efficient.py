import sys

sys.path.insert(0, "code/ch08")
import numpy as np
from attention import attention


def tiled_attention(Q, K, V, block=4):
    n, d = Q.shape  # m, l, o: running max, sum, output
    m = np.full(n, -np.inf)
    l = np.zeros(n)
    o = np.zeros((n, V.shape[1]))
    for j in range(0, n, block):  # one tile of keys and values
        s = Q @ K[j : j + block].T / np.sqrt(d)
        m_new = np.maximum(m, s.max(1))
        p = np.exp(s - m_new[:, None])
        scale = np.exp(m - m_new)  # rescale what was kept so far
        l = l * scale + p.sum(1)
        o = o * scale[:, None] + p @ V[j : j + block]
        m = m_new
    return o / l[:, None]


def phi(x):  # elu(x) + 1: always positive
    return np.where(x > 0, x + 1, np.exp(x))


def linear_attention_parallel(Q, K, V):
    A = np.tril(phi(Q) @ phi(K).T)  # n x n, no softmax
    return (A @ V) / A.sum(1, keepdims=True)


def linear_attention_recurrent(Q, K, V):
    S = np.zeros((K.shape[1], V.shape[1]))  # the whole memory:
    z = np.zeros(K.shape[1])
    out = []  # S and z
    for q, k, v in zip(phi(Q), phi(K), V):
        S += np.outer(k, v)
        z += k
        out.append(q @ S / (q @ z))
    return np.array(out)


def tiled_causal_attention(Q, K, V, block=4):
    """Online softmax with the same inclusive causal mask as dense attention."""
    if block < 1:
        raise ValueError("block must be positive")
    n, d = Q.shape
    result = np.empty((n, V.shape[1]))
    for row, query in enumerate(Q):
        maximum = -np.inf
        total = 0.0
        weighted = np.zeros(V.shape[1])
        for start in range(0, row + 1, block):
            stop = min(start + block, row + 1)
            scores = query @ K[start:stop].T / np.sqrt(d)
            updated_maximum = max(maximum, scores.max())
            probabilities = np.exp(scores - updated_maximum)
            rescale = np.exp(maximum - updated_maximum)
            total = total * rescale + probabilities.sum()
            weighted = weighted * rescale + probabilities @ V[start:stop]
            maximum = updated_maximum
        result[row] = weighted / total
    return result


if __name__ == "__main__":
    r = np.random.default_rng(0)
    Q, K, V = (r.normal(size=(10, 8)) for _ in range(3))
    exact = attention(Q, K, V)[0]
    print("tiled vs full (no mask):", np.abs(tiled_attention(Q, K, V) - exact).max())
    print(
        "parallel vs recurrent:",
        np.abs(
            linear_attention_parallel(Q, K, V) - linear_attention_recurrent(Q, K, V)
        ).max(),
    )
