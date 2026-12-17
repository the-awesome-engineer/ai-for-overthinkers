"""Chapter 29: roofline, decode throughput, quantization error and speculative decoding (Llama 3 8B, H100-class numbers as assumptions)."""

import numpy as np

PEAK, BW, MEM = (
    989e12,
    3.35e12,
    80e9,
)  # dense 16-bit FLOP/s, bytes/s, bytes (assumed, as in Chapters 11 and 12)
W8B = 8_030_261_248 * 2
KV = 131_072  # weight bytes in 16-bit, KV bytes per token (Chapter 11)


def attainable(intensity):
    return min(PEAK, BW * intensity)  # roofline


def step_time(batch, ctx, wbytes=W8B):
    return (
        wbytes + batch * ctx * KV
    ) / BW  # decode step: read weights once + every cache


def max_users(ctx, wbytes=W8B):
    return int((MEM - wbytes) // (ctx * KV))


def quant_error(
    w, bits=4, group=None
):  # absmax rounding to signed integers; mean squared error
    g = w.reshape(-1, group or len(w))
    q = 2 ** (bits - 1) - 1
    s = np.abs(g).max(1, keepdims=True) / q
    s = np.where(s == 0, 1, s)  # a zero group reconstructs exactly
    return float(((np.round(g / s) * s - g) ** 2).mean())


def speculate(p, q, rng):  # p target, q draft
    x = rng.choice(len(q), p=q)
    if rng.random() < min(1, p[x] / q[x]):
        return x
    r = np.maximum(p - q, 0)
    return rng.choice(len(p), p=r / r.sum())


def tokens_per_step(alpha, gamma):
    if not 0 <= alpha <= 1 or gamma < 0 or not isinstance(gamma, int):
        raise ValueError(
            "alpha must lie in [0,1] and gamma must be a nonnegative integer"
        )
    return sum(alpha**index for index in range(gamma + 1))


if __name__ == "__main__":
    print(PEAK / BW, [round(attainable(b) / PEAK, 3) for b in (1, 32, 295, 1000)])
    for b in (1, 8, 32, 59):
        print(b, round(step_time(b, 8192) * 1e3, 1), round(b / step_time(b, 8192)))
    print(max_users(8192), round(MEM / 1e9 - W8B / 1e9, 1))
    rng = np.random.default_rng(0)
    w = rng.standard_normal(1024)
    w2 = w.copy()
    w2[0] = 20
    print([round(quant_error(x, 4, g), 4) for x in (w, w2) for g in (None, 64)])
    p, q = np.array([0.5, 0.3, 0.15, 0.05]), np.array([0.25, 0.25, 0.25, 0.25])
    n = 100000
    print(
        np.round(
            np.bincount([speculate(p, q, rng) for _ in range(n)], minlength=4) / n, 3
        ),
        round(tokens_per_step(0.8, 4), 2),
    )
