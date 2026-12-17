import numpy as np
from collections import defaultdict


def train(data, order=4):  # counts of the next byte after each context
    c = [defaultdict(lambda: np.zeros(256)) for _ in range(order + 1)]
    for i, b in enumerate(data):
        for n in range(order + 1):
            if i >= n:
                c[n][data[i - n : i]][b] += 1
    return c


def next_byte_probs(c, ctx, kappa=2.0):  # back off from short to long contexts
    p = np.full(256, 1 / 256)
    for n in range(len(c)):
        t = c[n].get(ctx[len(ctx) - n :] if n else b"")
        if t is not None:
            lam = t.sum() / (
                t.sum() + kappa
            )  # trust a context more the more often it was seen
            p = lam * t / t.sum() + (1 - lam) * p
    return p


def entropies(c, data):  # bits of surprise about each next byte
    H = [0.0]
    for i in range(1, len(data)):
        p = next_byte_probs(c, data[max(0, i - len(c) + 1) : i])
        H.append(float(-(p * np.log2(p)).sum()))
    return np.array(H)


def patches(H, threshold):  # a new patch starts where the entropy is high
    starts = [0] + [i for i in range(1, len(H)) if H[i] > threshold]
    return [(a, b) for a, b in zip(starts, starts[1:] + [len(H)])]


def boundary_prob(q, k):  # H-Net: how unlike is this vector from the previous one?
    return 0.5 * (1 - q @ k / (np.linalg.norm(q) * np.linalg.norm(k)))


def ratio_loss(F, G, N):  # H-Net's compression-ratio loss
    return N / (N - 1) * ((N - 1) * F * G + (1 - F) * (1 - G))


if __name__ == "__main__":
    data = open("code/ch06/corpus.txt", "rb").read()
    cut = int(len(data) * 0.9)
    c = train(data[:cut])
    H = entropies(c, data[cut:])
    P = patches(H, 2.5)
    print(
        "mean entropy", H.mean().round(2), "bytes per patch", round(len(H) / len(P), 2)
    )
