"""Synthetic power-law validation. Run from the book root; requires NumPy."""

import numpy as np

for seed in range(5):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.5, 1.5, 120)
    y = 1.5 * x + rng.normal(0, 0.03, 120)
    order = rng.permutation(len(x))
    train, validation = order[:80], order[80:]
    p = (x[train] @ y[train]) / (x[train] @ x[train])
    train_mse = np.mean((p * x[train] - y[train]) ** 2)
    validation_mse = np.mean((p * x[validation] - y[validation]) ** 2)
    print(
        f"seed={seed} p={p:.6f} train={train_mse:.6f} validation={validation_mse:.6f}"
    )
    assert np.isfinite(train_mse + validation_mse)
    assert abs(p - 1.5) < 0.03
