import numpy as np


def v_ideal(x, t, data):
    """Best velocity field when the data is a list of points."""
    d2 = ((x[:, None, :] - t * data[None]) ** 2).sum(-1)
    if not 0 <= t < 1:
        raise ValueError("Conditional field requires 0 <= t < 1")
    logits = -d2 / (2 * (1 - t) ** 2)
    w = np.exp(logits - logits.max(axis=1, keepdims=True))
    x1_hat = (w / w.sum(1, keepdims=True)) @ data  # destination
    return (x1_hat - x) / (1 - t)


def euler(data, steps, n=400, seed=0, record=False):
    if steps < 1 or not isinstance(steps, int):
        raise ValueError("steps must be a positive integer")
    x = np.random.default_rng(seed).standard_normal((n, 2))
    xs = [x.copy()]
    for k in range(steps):
        x = x + v_ideal(x, k / steps, data) / steps
        xs.append(x.copy())
    return (x, xs) if record else x


RING = np.stack(
    [
        np.cos(np.linspace(0, 2 * np.pi, 200, endpoint=False)),
        np.sin(np.linspace(0, 2 * np.pi, 200, endpoint=False)),
    ],
    1,
)


def ring_error(x):  # mean distance from the circle
    return float(np.abs(np.linalg.norm(x, axis=1) - 1).mean())


if __name__ == "__main__":
    for s in (1, 2, 4, 8, 50):
        print(s, round(ring_error(euler(RING, s)), 3))
    x0, x1 = -1.0, 2.0
    print(0.25 * x1 + 0.75 * x0, x1 - x0)
