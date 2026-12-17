"""Independent small checks for boundary cases in the later chapters."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chapter_regressions import load
import numpy as np
from itertools import product
import hashlib, json

audio = load("code/ch21/audio.py")
rng = np.random.default_rng(31)
p = rng.dirichlet(np.ones(3), size=4)
for target in ("", "a", "ab", "aa"):
    oracle = sum(
        np.prod([p[t, "ab_".index(c)] for t, c in enumerate(path)])
        for path in product("ab_", repeat=4)
        if audio.ctc_collapse(path) == target
    )
    np.testing.assert_allclose(
        audio.ctc_probability(p, target, "ab"), oracle, atol=1e-14
    )
offbin = audio.dft(np.cos(2 * np.pi * 7.3 * np.arange(64) / 64))
assert np.count_nonzero(offbin > 0.05) > 1
lora = load("code/ch14/lora.py")
for seed in (3, 11, 29):
    r = np.random.default_rng(seed)
    w = r.normal(size=(2, 3))
    true_a = r.normal(size=(1, 3)) * 0.1
    true_b = r.normal(size=(2, 1)) * 0.1
    train = r.normal(size=(100, 3))
    test = r.normal(size=(80, 3))
    y = train @ (w + true_b @ true_a).T
    yt = test @ (w + true_b @ true_a).T
    a = r.normal(size=(1, 3)) * 0.1
    b = np.zeros((2, 1))
    baseline = np.mean((test @ w.T - yt) ** 2)
    for _ in range(12000):
        _, a, b = lora.squared_error_step(train, y, w, a, b, 0.2, alpha=1)
    heldout = np.mean((lora.lora_forward(test, w, a, b, 1) - yt) ** 2)
    assert heldout < baseline * 0.1, (seed, baseline, heldout)
    print("LoRA held-out", seed, baseline, heldout)
# Exact two-action policy-gradient step: expected reward increases.
logits = np.zeros(2)
rewards = np.array([0.0, 1.0])
policy = np.exp(logits) / np.exp(logits).sum()
logits += 0.1 * policy * (rewards - policy @ rewards)
assert (np.exp(logits) / np.exp(logits).sum()) @ rewards > policy @ rewards
# A documented capacity2 top1 dispatcher over8tokens: skewed vs bias-balanced.
scores = np.tile([2.0, 1.0], (8, 1))
scores[4:, 1] += 0.5
before = np.bincount(scores.argmax(1), minlength=2)
bias = np.array([0.0, 0.75])
after = np.bincount((scores + bias).argmax(1), minlength=2)
assert np.maximum(before - 2, 0).sum() == 6 and np.maximum(after - 2, 0).sum() == 4
units = load("code/ch19/units.py")
from pathlib import Path

data = (Path(__file__).resolve().parents[2] / "code/ch06/corpus.txt").read_bytes()
cut = int(len(data) * 0.9)
model = units.train(data[:cut])
held = data[cut:]
H = units.entropies(model, held)
nll = np.mean(
    [
        -np.log2(units.next_byte_probs(model, held[max(0, i - 4) : i])[b])
        for i, b in enumerate(held)
    ]
)
print(
    json.dumps(
        {
            "sha256": hashlib.sha256(data).hexdigest(),
            "train_bytes": cut,
            "heldout_bytes": len(held),
            "mean_entropy": float(H.mean()),
            "mean_NLL_bits": float(nll),
            "bytes_per_patch": len(held) / len(units.patches(H, 2.5)),
        },
        indent=2,
    )
)
print(
    "CTC forward DP equals81-path oracle, repeated letters; leakage, policy update, capacity controls pass."
)
