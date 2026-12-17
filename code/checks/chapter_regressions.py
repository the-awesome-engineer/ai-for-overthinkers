"""Focused regressions for the numerical corrections in Chapters 12–21.

Run from the book root with Python and NumPy installed.
"""

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load(relative):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    import sys

    sys.path.insert(0, str(ROOT / "code/ch08"))
    rng = np.random.default_rng(17)
    lora = load("code/ch14/lora.py")
    x = rng.normal(size=(4, 3))
    weights = rng.normal(size=(2, 3))
    adapter_a = rng.normal(size=(1, 3)) * 0.1
    adapter_b = np.zeros((2, 1))
    target = x @ weights.T + x[:, :2] * 0.1
    original = weights.copy()
    losses = []
    for _ in range(200):
        loss, adapter_a, adapter_b = lora.squared_error_step(
            x, target, weights, adapter_a, adapter_b, 0.1, alpha=1
        )
        losses.append(loss)
    assert losses[-1] < losses[0]
    np.testing.assert_array_equal(weights, original)
    np.testing.assert_allclose(
        lora.lora_forward(x, weights, adapter_a, adapter_b, 1),
        x @ lora.merge(weights, adapter_a, adapter_b, 1).T,
        atol=1e-12,
    )
    print(
        "LoRA update lowers toy loss and merge preserves output", losses[0], losses[-1]
    )

    efficient = load("code/ch16/efficient.py")
    queries = rng.normal(size=(11, 5))
    keys = rng.normal(size=(11, 5))
    values = rng.normal(size=(11, 3))
    scores = queries @ keys.T / np.sqrt(5)
    scores[np.triu_indices(11, 1)] = -np.inf
    probability = np.exp(scores - scores.max(axis=1, keepdims=True))
    probability /= probability.sum(axis=1, keepdims=True)
    reference = probability @ values
    for block in (1, 4, 20):
        np.testing.assert_allclose(
            efficient.tiled_causal_attention(queries, keys, values, block),
            reference,
            atol=1e-12,
        )
    np.testing.assert_allclose(
        efficient.linear_attention_parallel(queries, keys, values),
        efficient.linear_attention_recurrent(queries, keys, values),
        atol=1e-12,
    )
    print("Causal tiles and linear-attention recurrence match their dense references")

    ssm = load("code/ch17/ssm.py")
    decay = np.array([0.0, -1e-12, -1.0])
    transition, gain = ssm.discretize(decay, np.ones(3), 0.5)
    np.testing.assert_allclose(gain[:2], [0.5, 0.5], atol=1e-12)
    sequence = rng.normal(size=13)
    np.testing.assert_allclose(
        ssm.ssm_recurrent(sequence, decay, np.ones(3), np.ones(3), 0.5),
        ssm.ssm_conv(sequence, decay, np.ones(3), np.ones(3), 0.5),
        atol=1e-12,
    )
    for length in (1, 2, 7, 16, 37):
        a = rng.uniform(0.1, 0.9, length)
        b = rng.normal(size=length)
        sequential = []
        state = 0.0
        for factor, offset in zip(a, b):
            state = factor * state + offset
            sequential.append(state)
        np.testing.assert_allclose(ssm.scan(a, b), sequential, atol=1e-12)
    print("SSM zero/near-zero discretization and odd/even scan cases pass")

    moe = load("code/ch18/moe.py")
    _, selected, gating = moe.route(np.ones((1, 1)), np.array([[2, 0.5, 1.5, -1]]), 2)
    np.testing.assert_array_equal(selected, [[0, 2]])
    np.testing.assert_allclose(gating, [[0.6224593312, 0.3775406688]], atol=1e-10)
    print("Router chooses the right experts with correctly oriented softmax weights")

    audio = load("code/ch21/audio.py")
    for n in (63, 64):
        signal = np.cos(2 * np.pi * 7 * np.arange(n) / n)
        spectrum = audio.dft(signal)
        np.testing.assert_allclose(spectrum[7], 1, atol=1e-12)
    frames = audio.stft(np.zeros(480000))
    assert frames.shape == (2998, 257)
    assert audio.mel_filters().shape == (80, 257)
    assert audio.ctc_collapse("hh_e_ll_lo") == "hello"
    assert audio.count_alignments("ab", 4, "ab") == 15
    np.testing.assert_allclose(
        audio.wer("the cat sat on the mat", "the cat sit on mat"), 1 / 3
    )
    try:
        audio.wer("", "word")
    except ValueError:
        pass
    else:
        raise AssertionError("Empty-reference WER must be rejected")
    print("DFT amplitudes, STFT/mel shapes, CTC collapse and WER pass")


if __name__ == "__main__":
    main()
