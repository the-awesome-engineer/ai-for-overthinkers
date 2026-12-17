import numpy as np

T = 1000
BETA = np.linspace(1e-4, 0.02, T)  # the DDPM noise schedule
ABAR = np.cumprod(1 - BETA)  # how much of the original signal is left at step t


def noisy(x0, t, eps):  # forward process in one jump
    return np.sqrt(ABAR[t]) * x0 + np.sqrt(1 - ABAR[t]) * eps


def ideal_eps(xt, t, data):
    """The best possible noise predictor when the 'dataset' is a list of points."""
    a = ABAR[t]
    w = np.exp(
        -((xt[:, None, :] - np.sqrt(a) * data[None]) ** 2).sum(-1) / (2 * (1 - a))
    )
    x0_hat = (
        w / w.sum(1, keepdims=True)
    ) @ data  # average of the points that could have produced xt
    return (xt - np.sqrt(a) * x0_hat) / np.sqrt(1 - a)


def sample(data, n=300, seed=0, keep=()):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 2))
    path = {}
    for t in range(T - 1, -1, -1):  # noise back to data
        eps = ideal_eps(x, t, data)  # a trained network goes here
        x = (x - BETA[t] / np.sqrt(1 - ABAR[t]) * eps) / np.sqrt(1 - BETA[t])
        if t > 0:
            x = x + np.sqrt(BETA[t]) * rng.standard_normal(x.shape)
        if t in keep:
            path[t] = x.copy()
    return x, path


RING = np.stack(
    [
        np.cos(np.linspace(0, 2 * np.pi, 200, endpoint=False)),
        np.sin(np.linspace(0, 2 * np.pi, 200, endpoint=False)),
    ],
    1,
)
if __name__ == "__main__":
    x, _ = sample(RING)
    r = np.linalg.norm(x, axis=1)
    print(np.round(ABAR[[0, 249, 499, 749, 999]], 4))
    print(round(r.mean(), 3), round(r.std(), 3))
