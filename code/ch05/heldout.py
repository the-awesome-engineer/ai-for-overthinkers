"""Train-only PCA versus a one-dimensional tanh autoencoder on an arc."""

import json
from pathlib import Path
import numpy as np


def data(rng, n):
    angle = rng.uniform(0.2, np.pi - 0.2, n)
    return np.c_[np.cos(angle), np.sin(angle)] + rng.normal(0, 0.03, (n, 2))


def predict(X, P):
    W1, b1, W2, b2, W3, b3, W4, b4 = P
    a = np.tanh(X @ W1 + b1)
    z = a @ W2 + b2
    b = np.tanh(z @ W3 + b3)
    return b @ W4 + b4, (a, z, b)


def fit(X, seed, steps=6000):
    r = np.random.default_rng(seed)
    P = [
        r.normal(0, 0.7, (2, 8)),
        np.zeros(8),
        r.normal(0, 0.7, (8, 1)),
        np.zeros(1),
        r.normal(0, 0.7, (1, 8)),
        np.zeros(8),
        r.normal(0, 0.7, (8, 2)),
        np.zeros(2),
    ]
    m = [np.zeros_like(p) for p in P]
    v = [np.zeros_like(p) for p in P]
    for t in range(1, steps + 1):
        out, (a, z, b) = predict(X, P)
        d = 2 * (out - X) / len(X)
        db = (d @ P[6].T) * (1 - b * b)
        dz = db @ P[4].T
        da = (dz @ P[2].T) * (1 - a * a)
        G = [
            X.T @ da,
            da.sum(0),
            a.T @ dz,
            dz.sum(0),
            z.T @ db,
            db.sum(0),
            b.T @ d,
            d.sum(0),
        ]
        for p, g, mi, vi in zip(P, G, m, v):
            mi *= 0.9
            mi += 0.1 * g
            vi *= 0.999
            vi += 0.001 * g * g
            p -= 0.02 * (mi / (1 - 0.9**t)) / (np.sqrt(vi / (1 - 0.999**t)) + 1e-8)
    return P


def main():
    rows = []
    for seed in range(5):
        r = np.random.default_rng(seed)
        train, test = data(r, 300), data(r, 1000)
        mu = train.mean(0)
        x = train - mu
        z = test - mu
        _, _, vh = np.linalg.svd(x, full_matrices=False)
        axis = vh[:1]
        P = fit(x, seed + 100)
        error = lambda a, b: float(np.mean(np.sum((a - b) ** 2, axis=1)))
        rows.append(
            dict(
                seed=seed,
                pca_train=error(x, x @ axis.T @ axis),
                pca_test=error(z, z @ axis.T @ axis),
                ae_train=error(x, predict(x, P)[0]),
                ae_test=error(z, predict(z, P)[0]),
            )
        )
    result = dict(
        task="noisy semicircle, squared Euclidean error per point",
        train=300,
        test=1000,
        seeds=list(range(5)),
        bottleneck=1,
        ae_parameters=67,
        ae_steps=6000,
        rows=rows,
    )
    Path(__file__).with_name("heldout-results.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    for key in ("pca_train", "pca_test", "ae_train", "ae_test"):
        a = [row[key] for row in rows]
        print(key, "median", np.median(a), "range", min(a), max(a))


if __name__ == "__main__":
    main()
