import numpy as np


def norm(a):
    lengths = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError("Cannot normalize a zero vector")
    return a / lengths


def softmax_ce(logits, labels):
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -logp[np.arange(len(labels)), labels].mean()


def clip_loss(img, txt, temperature=0.07):
    if img.ndim != 2 or txt.shape != img.shape or len(img) == 0:
        raise ValueError("Expected equal nonempty [batch, width] arrays")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    logits = norm(img) @ norm(txt).T / temperature  # N x N table
    y = np.arange(len(img))  # pair i is the match
    return (
        (softmax_ce(logits, y) + softmax_ce(logits.T, y)) / 2,
        logits,
    )


IMG = np.array([[1, 0], [0, 1], [1, 1]], float)  # made up
TXT = np.array([[1, 0.3], [0.2, 1], [1, 0.8]], float)
if __name__ == "__main__":
    loss, logits = clip_loss(IMG, TXT)
    print(np.round(norm(IMG) @ norm(TXT).T, 3))
    print(np.round(logits, 1), round(loss, 3))
    print(round(clip_loss(IMG, IMG[[1, 2, 0]])[0], 3))
