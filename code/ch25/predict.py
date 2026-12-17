import numpy as np

N, SIGMA = 16, 0.5  # frame size, noise


def frame(col, rng):
    f = np.zeros((N, N))
    f[N // 2, col] = 1.0  # the dot
    return f + SIGMA * rng.standard_normal((N, N))


def pixel_loss(pred_col, true_col, trials=20000, seed=0):
    """Summed squared error of a clean-dot predictor."""
    rng = np.random.default_rng(seed)
    clean = np.zeros((N, N))
    clean[N // 2, pred_col] = 1.0
    losses = []
    for _ in range(trials):
        losses.append(((frame(true_col, rng) - clean) ** 2).sum())
    return np.mean(losses)


if __name__ == "__main__":
    right, wrong = pixel_loss(6, 6), pixel_loss(5, 6)
    print(round(right, 1), round(wrong, 1), round((wrong - right) / wrong * 100, 1))
