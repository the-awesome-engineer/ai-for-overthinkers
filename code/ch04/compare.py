"""Matched-budget nonlinear classification optimizer comparison."""

import json
from pathlib import Path
import numpy as np


def loss_grad(P, X, y):
    h = np.tanh(X @ P[0] + P[1])
    z = h @ P[2] + P[3]
    loss = np.mean(np.logaddexp(0, z) - y * z)
    dz = (1 / (1 + np.exp(-z)) - y) / len(y)
    dh = (dz @ P[2].T) * (1 - h * h)
    return float(loss), [X.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0)], z


def fit(initial, X, y, kind, lr, seed):
    P = [p.copy() for p in initial]
    m = [np.zeros_like(p) for p in P]
    v = [p.copy() for p in m]
    rng = np.random.default_rng(seed)
    for t in range(1, 601):
        idx = rng.integers(0, len(y), 64)
        _, G, _ = loss_grad(P, X[idx], y[idx])
        for j, (p, g) in enumerate(zip(P, G)):
            if kind == "SGD":
                update = g
            elif kind == "momentum":
                m[j] = 0.9 * m[j] + g
                update = m[j]
            else:
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                update = (m[j] / (1 - 0.9**t)) / (np.sqrt(v[j] / (1 - 0.999**t)) + 1e-8)
            if j in (0, 2):
                p *= 1 - lr * 0.001
            p -= lr * update
    return P


def main():
    rows = []
    grids = {
        "SGD": [0.1, 0.3, 1.0],
        "momentum": [0.03, 0.1, 0.3],
        "AdamW": [0.003, 0.01, 0.03],
    }
    for seed in range(5):
        r = np.random.default_rng(seed)
        X = r.uniform(-1, 1, (1500, 2))
        y = (np.sum(X * X, axis=1) > 0.5).astype(float)[:, None]
        initial = [
            r.normal(0, 0.5, (2, 8)),
            np.zeros(8),
            r.normal(0, 0.5, (8, 1)),
            np.zeros(1),
        ]
        for kind, lrs in grids.items():
            candidates = [
                fit(initial, X[:400], y[:400], kind, lr, seed + 100) for lr in lrs
            ]
            validation = [loss_grad(P, X[400:600], y[400:600])[0] for P in candidates]
            best = int(np.argmin(validation))
            P = candidates[best]
            train = loss_grad(P, X[:400], y[:400])[0]
            test, _, z = loss_grad(P, X[600:], y[600:])
            rows.append(
                dict(
                    seed=seed,
                    optimizer=kind,
                    lr=lrs[best],
                    train_loss=train,
                    validation_loss=validation[best],
                    test_loss=test,
                    test_accuracy=float(np.mean((z >= 0) == y[600:])),
                )
            )
    result = dict(
        task="noiseless circle classification",
        train=400,
        validation=200,
        test=900,
        steps=600,
        batch=64,
        seeds=list(range(5)),
        lr_grids=grids,
        decoupled_decay=0.001,
        decay_parameters="weights only",
        momentum=0.9,
        adam_betas=[0.9, 0.999],
        adam_epsilon=1e-8,
        rows=rows,
    )
    Path(__file__).with_name("comparison-results.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    for kind in grids:
        for key in ("test_loss", "test_accuracy"):
            a = [r[key] for r in rows if r["optimizer"] == kind]
            print(kind, key, np.median(a), min(a), max(a))


if __name__ == "__main__":
    main()
