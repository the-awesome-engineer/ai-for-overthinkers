"""A complete CPU decoder lab. Run from the book root with Python and NumPy.

The synthetic source emits cyclic digits with independently sampled starts.
Validation measures that source only. This is a mechanics lab, not a language benchmark.
All parameters train, including embeddings, positions, attention, and the FFN.
"""

import json
import numpy as np


def softmax(x):
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def rms(x):
    scale = 1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    return x * scale, scale


def rms_backward(gradient, x, scale):
    return scale * gradient - x * scale**3 * np.mean(
        gradient * x, axis=-1, keepdims=True
    )


def initialize(seed=7, width=16, hidden=32, context=16, vocab=4):
    rng = np.random.default_rng(seed)
    weights = {
        "E": rng.normal(0, 0.1, (vocab, width)),
        "P": rng.normal(0, 0.1, (context, width)),
    }
    shapes = {
        "Q": (width, width),
        "K": (width, width),
        "V": (width, width),
        "O": (width, width),
        "A": (width, hidden),
        "B": (hidden, width),
    }
    for name, shape in shapes.items():
        weights[name] = rng.normal(0, 1 / np.sqrt(shape[0]), shape)
    return weights


def forward(tokens, weights):
    """One pre-norm causal head, a tanh FFN, final RMSNorm, tied unembedding."""
    x = weights["E"][tokens] + weights["P"][: tokens.shape[1]]
    h, sx = rms(x)
    q, k, v = [h @ weights[name] for name in ("Q", "K", "V")]
    scores = q @ k.swapaxes(-1, -2) / np.sqrt(x.shape[-1])
    causal = np.tril(np.ones(scores.shape[-2:], dtype=bool))
    attention = softmax(np.where(causal, scores, -np.inf))
    mixed = attention @ v
    y = x + mixed @ weights["O"]
    normalized, sy = rms(y)
    hidden = np.tanh(normalized @ weights["A"])
    z = y + hidden @ weights["B"]
    final, sz = rms(z)
    logits = final @ weights["E"].T
    saved = (
        tokens,
        x,
        h,
        sx,
        q,
        k,
        v,
        attention,
        mixed,
        y,
        normalized,
        sy,
        hidden,
        z,
        final,
        sz,
    )
    return logits, saved


def loss_and_gradients(tokens, targets, weights):
    logits, saved = forward(tokens, weights)
    probabilities = softmax(logits)
    row, col = np.indices(targets.shape)
    logsumexp = np.log(np.exp(logits - logits.max(-1, keepdims=True)).sum(-1))
    loss = np.mean(logsumexp + logits.max(-1) - logits[row, col, targets])
    derivative = probabilities.copy()
    derivative[row, col, targets] -= 1
    derivative /= targets.size
    (
        tokens,
        x,
        h,
        sx,
        q,
        k,
        v,
        attention,
        mixed,
        y,
        normalized,
        sy,
        hidden,
        z,
        final,
        sz,
    ) = saved
    gradients = {name: np.zeros_like(value) for name, value in weights.items()}
    gradients["E"] = np.einsum("btv,btd->vd", derivative, final)
    dz = rms_backward(derivative @ weights["E"], z, sz)
    gradients["B"] = np.einsum("bth,btd->hd", hidden, dz)
    dhidden = (dz @ weights["B"].T) * (1 - hidden**2)
    gradients["A"] = np.einsum("btd,bth->dh", normalized, dhidden)
    dy = dz + rms_backward(dhidden @ weights["A"].T, y, sy)
    gradients["O"] = np.einsum("bti,btj->ij", mixed, dy)
    dmixed = dy @ weights["O"].T
    dattention = dmixed @ v.swapaxes(-1, -2)
    dv = attention.swapaxes(-1, -2) @ dmixed
    dscores = attention * (dattention - (dattention * attention).sum(-1, keepdims=True))
    dscores /= np.sqrt(x.shape[-1])
    dq, dk = dscores @ k, dscores.swapaxes(-1, -2) @ q
    dh = np.zeros_like(h)
    for name, derivative in (("Q", dq), ("K", dk), ("V", dv)):
        gradients[name] = np.einsum("bti,btj->ij", h, derivative)
        dh += derivative @ weights[name].T
    dx = dy + rms_backward(dh, x, sx)
    np.add.at(gradients["E"], tokens, dx)
    gradients["P"][: tokens.shape[1]] = dx.sum(axis=0)
    return float(loss), gradients


def cached_step(token, position, weights, cache):
    """Append one token. The cache contains normalized, projected K and V."""
    x = weights["E"][[token]] + weights["P"][[position]]
    h, _ = rms(x)
    q, k, v = [h @ weights[name] for name in ("Q", "K", "V")]
    keys = np.concatenate((cache[0], k))
    values = np.concatenate((cache[1], v))
    attention = softmax(q @ keys.T / np.sqrt(x.shape[-1]))
    y = x + attention @ values @ weights["O"]
    normalized, _ = rms(y)
    z = y + np.tanh(normalized @ weights["A"]) @ weights["B"]
    final, _ = rms(z)
    return (final @ weights["E"].T)[0], (keys, values)


def gradient_check():
    """Central differences exercise every trained parameter group in float64."""
    weights = initialize(width=4, hidden=6)
    tokens = np.array([[0, 1, 2], [1, 2, 3]])
    targets = (tokens + 1) % 4
    _, gradients = loss_and_gradients(tokens, targets, weights)
    errors = []
    for name, parameter in weights.items():
        for index in (0, min(5, parameter.size - 1)):
            original = parameter.flat[index]
            parameter.flat[index] = original + 1e-5
            plus, _ = loss_and_gradients(tokens, targets, weights)
            parameter.flat[index] = original - 1e-5
            minus, _ = loss_and_gradients(tokens, targets, weights)
            parameter.flat[index] = original
            numerical = (plus - minus) / 2e-5
            analytic = gradients[name].flat[index]
            errors.append(
                abs(numerical - analytic) / max(1e-7, abs(numerical) + abs(analytic))
            )
    assert max(errors) < 1e-5, max(errors)
    return max(errors)


def main():
    gradient_error = gradient_check()
    weights = initialize()
    rng = np.random.default_rng(11)
    # Independent draws from the same four-start grammar, with overlapping strings.
    # A natural-language evaluation must split documents before making windows.
    train = (rng.integers(0, 4, (64, 1)) + np.arange(13)) % 4
    validation = (np.random.default_rng(12).integers(0, 4, (32, 1)) + np.arange(13)) % 4
    momentum = {name: np.zeros_like(p) for name, p in weights.items()}
    variance = {name: np.zeros_like(p) for name, p in weights.items()}
    curve = []
    for step in range(1, 301):
        loss, gradients = loss_and_gradients(train[:, :-1], train[:, 1:], weights)
        for name, parameter in weights.items():
            momentum[name] = 0.9 * momentum[name] + 0.1 * gradients[name]
            variance[name] = 0.99 * variance[name] + 0.01 * gradients[name] ** 2
            update = (momentum[name] / (1 - 0.9**step)) / (
                np.sqrt(variance[name] / (1 - 0.99**step)) + 1e-8
            )
            parameter -= 0.003 * update
        if step in (1, 50, 100, 200, 300):
            held_out, _ = loss_and_gradients(
                validation[:, :-1], validation[:, 1:], weights
            )
            curve.append(
                {
                    "step": step,
                    "train_nats": round(loss, 6),
                    "validation_nats": round(held_out, 6),
                }
            )
    prefix = [0, 1, 2]
    empty = np.zeros((0, weights["E"].shape[1]))
    cache = (empty.copy(), empty.copy())
    max_cache_error = 0.0
    for position, token in enumerate(prefix):
        cached, cache = cached_step(token, position, weights, cache)
        uncached = forward(np.array([prefix[: position + 1]]), weights)[0][0, -1]
        max_cache_error = max(max_cache_error, float(np.max(abs(cached - uncached))))
    generated = prefix.copy()
    for _ in range(8):
        token = int(np.argmax(cached))
        generated.append(token)
        cached, cache = cached_step(token, len(generated) - 1, weights, cache)
    assert curve[-1]["validation_nats"] < 0.05
    assert max_cache_error < 1e-10
    assert generated == [i % 4 for i in range(11)]
    print(
        json.dumps(
            {
                "parameters": sum(p.size for p in weights.values()),
                "curve": curve,
                "generated": generated,
                "gradient_relative_error": gradient_error,
                "cache_max_error": max_cache_error,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
