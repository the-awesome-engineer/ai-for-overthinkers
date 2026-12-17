import numpy as np


def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def attention(Q, K, V, causal=False):
    scores = Q @ np.swapaxes(K, -1, -2) / np.sqrt(K.shape[-1])
    if causal:
        if scores.shape[-2] != scores.shape[-1]:
            raise ValueError("causal requires square Q/K; offset not inferred")
        mask = np.tril(np.ones(scores.shape[-2:], dtype=bool))
        scores = np.where(mask, scores, -np.inf)
    w = softmax(scores)
    return w @ V, w


if __name__ == "__main__":
    # a lookup table of three entries; one query asks "which entry is most like me?"
    K = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 2.0]])  # keys
    V = np.array([[10.0], [20.0], [30.0]])  # values
    q = np.array([[3.0, 1.0]])  # one query
    out, w = attention(q, K, V)
    print(np.round(w, 3), np.round(out, 2))
