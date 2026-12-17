import numpy as np


def discretize(A, B, dt):  # A < 0: one per state number
    Ab = np.exp(dt * A)
    gain = np.divide(
        np.expm1(dt * A),
        A,
        out=np.full_like(Ab, dt),
        where=A != 0,
    )
    return Ab, gain * B  # zero-order hold, including A = 0


def ssm_recurrent(x, A, B, C, dt):
    Ab, Bb = discretize(A, B, dt)
    h = np.zeros_like(A)
    y = []
    for xt in x:
        h = Ab * h + Bb * xt
        y.append(C @ h)
    return np.array(y)


def ssm_conv(x, A, B, C, dt):  # same map, one convolution
    Ab, Bb = discretize(A, B, dt)
    kernel = [C @ (Ab**k * Bb) for k in range(len(x))]
    return np.convolve(x, kernel)[: len(x)]


def scan(a, b):  # h_t = a_t * h_(t-1) + b_t
    if len(a) == 1:
        return b.copy()
    m = len(a) // 2
    e, o = slice(0, 2 * m, 2), slice(1, 2 * m, 2)
    h = np.empty_like(b)
    h[0] = b[0]
    # combine steps in pairs: the problem is half as long
    h[o] = scan(a[o] * a[e], a[o] * b[e] + b[o])
    i = np.arange(2, len(a), 2)  # then fill in the other steps
    h[i] = a[i] * h[i - 1] + b[i]
    return h


def delta_update(S, k, v, beta=1.0):  # overwrite the value under key k
    return S + beta * np.outer(k, v - S.T @ k)


if __name__ == "__main__":
    r = np.random.default_rng(0)
    A = -np.arange(1.0, 5.0)
    B = r.normal(size=4)
    C = r.normal(size=4)
    x = r.normal(size=50)
    print(
        "recurrent vs convolution:",
        np.abs(ssm_recurrent(x, A, B, C, 0.1) - ssm_conv(x, A, B, C, 0.1)).max(),
    )
    a, b = r.uniform(0.5, 1, 37), r.normal(size=37)
    h = [b[0]]
    for t in range(1, 37):
        h.append(a[t] * h[-1] + b[t])
    print("scan vs loop:", np.abs(scan(a, b) - np.array(h)).max())
