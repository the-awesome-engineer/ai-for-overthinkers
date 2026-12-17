import numpy as np


def lora_forward(x, W, A, B, alpha=16):
    r = A.shape[0]  # frozen path + low-rank path
    return x @ W.T + (alpha / r) * (x @ A.T) @ B.T


def merge(W, A, B, alpha=16):  # fold the update into W
    return W + (alpha / A.shape[0]) * B @ A


def squared_error_step(x, target, W, A, B, learning_rate=0.01, alpha=16):
    """One full-batch adapter step with frozen W and mean squared error."""
    output = lora_forward(x, W, A, B, alpha)
    gradient = 2 * (output - target) / output.size
    scale = alpha / A.shape[0]
    hidden = x @ A.T
    gradient_B = scale * gradient.T @ hidden
    gradient_A = scale * (gradient @ B).T @ x
    loss = np.mean((output - target) ** 2)
    return loss, A - learning_rate * gradient_A, B - learning_rate * gradient_B


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    d, r = 64, 4
    W = rng.normal(size=(d, d))
    A = rng.normal(size=(r, d)) * 0.02
    B = np.zeros((d, r))
    x = rng.normal(size=(3, d))
    print("start", np.abs(lora_forward(x, W, A, B) - x @ W.T).max())
    B = rng.normal(size=(d, r)) * 0.02  # pretend training moved B
    print(
        "merged",
        np.abs(lora_forward(x, W, A, B) - x @ merge(W, A, B).T).max() < 1e-9,
        "params",
        d * d,
        r * 2 * d,
    )
