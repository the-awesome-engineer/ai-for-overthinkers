import numpy as np


def adamw(
    grads,
    lr=1e-3,
    b1=0.9,
    b2=0.999,
    eps=1e-8,
    wd=0.0,
    w=1.0,
):
    m = v = 0.0
    for t, g in enumerate(grads, start=1):
        m = b1 * m + (1 - b1) * g  # gradient mean
        v = b2 * v + (1 - b2) * g**2  # squared-gradient mean
        m_hat = m / (1 - b1**t)  # correct initialization bias
        v_hat = v / (1 - b2**t)
        step = lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * w)
        w -= step
        print(f"t={t}  m_hat={m_hat:.4f}  " f"v_hat={v_hat:.5f}  step={step:.6f}")
    return w


adamw([0.5, 0.3])
