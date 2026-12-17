"""Independent train/validation/test baseline selection, NumPy only."""

import json
from pathlib import Path
import numpy as np


def tree(X, y, depth):
    if depth == 0 or len(y) < 10:
        return float(y.mean())
    best = None
    for j in range(X.shape[1]):
        for cut in np.quantile(X[:, j], np.linspace(0.1, 0.9, 9)):
            left = X[:, j] <= cut
            if left.all() or not left.any():
                continue
            score = sum(len(v) * v.var() for v in (y[left], y[~left]))
            if best is None or score < best[0]:
                best = (score, j, cut, left)
    if best is None:
        return float(y.mean())
    _, j, cut, left = best
    return (
        j,
        float(cut),
        tree(X[left], y[left], depth - 1),
        tree(X[~left], y[~left], depth - 1),
    )


def tree_prob(node, X):
    if isinstance(node, float):
        return np.full(len(X), node)
    j, cut, a, b = node
    left = X[:, j] <= cut
    out = np.empty(len(X))
    out[left] = tree_prob(a, X[left])
    out[~left] = tree_prob(b, X[~left])
    return out


def main():
    rows = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X = rng.uniform(-1, 1, (1500, 2))
        y = (np.sum(X**2, axis=1) > 0.5).astype(float)
        train, val, test = slice(0, 400), slice(400, 600), slice(600, None)
        # Linear regression is measured on a separate continuous target.
        target = 1 + 2 * X[:, 0] - 3 * X[:, 1] + rng.normal(0, 0.1, len(X))
        design = np.c_[np.ones(len(X)), X]
        coef = np.linalg.lstsq(design[train], target[train], rcond=None)[0]
        w = np.zeros(3)
        for _ in range(1000):
            p = 1 / (1 + np.exp(-design[train] @ w))
            w -= 0.1 * design[train].T @ (p - y[train]) / 400
        candidates = [tree(X[train], y[train], d) for d in (1, 2, 3, 4, 5)]
        scores = [np.mean((tree_prob(t, X[val]) >= 0.5) == y[val]) for t in candidates]
        chosen = int(np.argmax(scores))
        t = candidates[chosen]
        rows.append(
            dict(
                seed=seed,
                tree_depth=chosen + 1,
                ols_test_mse=float(np.mean((design[test] @ coef - target[test]) ** 2)),
                constant_test_accuracy=float(
                    np.mean((y[train].mean() >= 0.5) == y[test])
                ),
                logistic_test_accuracy=float(
                    np.mean((design[test] @ w >= 0) == y[test])
                ),
                tree_test_accuracy=float(
                    np.mean((tree_prob(t, X[test]) >= 0.5) == y[test])
                ),
            )
        )
    Path(__file__).with_name("baseline-results.json").write_text(
        json.dumps(dict(train=400, validation=200, test=900, rows=rows), indent=2)
    )
    for key in rows[0]:
        if key not in ("seed", "tree_depth"):
            a = [row[key] for row in rows]
            print(key, np.median(a), min(a), max(a))


if __name__ == "__main__":
    main()
