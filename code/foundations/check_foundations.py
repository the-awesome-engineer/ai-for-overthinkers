"""Regression checks for the numerical teaching examples in Chapters 1–11."""

import contextlib
import hashlib
import importlib.util
import io
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/ch11"))


def load(relative):
    spec = importlib.util.spec_from_file_location(Path(relative).stem, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


vectors = load("code/ch02/vectors.py")
assert np.isclose(vectors.cosine(np.array([9.0, 1.0]), np.array([3.6, 0.4])), 1)
try:
    vectors.cosine(np.zeros(2), np.ones(2))
except ValueError:
    pass
else:
    raise AssertionError("zero norm must be rejected")
surprise = load("code/ch02/surprise.py")
probabilities = surprise.softmax([[1000.0, 1001.0, 1002.0], [0.0, 0.0, 0.0]])
assert np.all(np.isfinite(probabilities))
np.testing.assert_allclose(probabilities.sum(-1), 1)
assert np.isinf(surprise.cross_entropy([1.0, 0.0], [0.0, 1.0]))
assert surprise.cross_entropy([1.0, 0.0], [1.0, 0.0]) == 0

a = np.array([0.387, 0.723, 1, 1.524, 5.20, 9.58, 19.2, 30.05])
period = np.array([0.241, 0.615, 1, 1.881, 11.86, 29.4, 83.75, 163.7])
x, y = np.log10(a), np.log10(period)
fitted = x @ y / (x @ x)
assert np.isclose(fitted, 1.498129876, atol=1e-9)
assert np.isclose(np.mean((1.5 * x - y) ** 2), 3.14992559e-6)
assert np.isclose(np.mean((fitted * x - y) ** 2), 7.32373694e-7)

xor = load("code/ch03/xor.py")
assert np.all((xor.p > 0.5) == xor.y.astype(bool))
assert xor.check_gradient() < 1e-8
# A stable binary loss at extreme logits, with its analytic derivative.
logits = np.array([-1000.0, 0.0, 1000.0])
targets = np.array([0.0, 1.0, 1.0])
bce = np.logaddexp(0.0, logits) - targets * logits
assert np.all(np.isfinite(bce))
assert np.isclose(bce[1], np.log(2))

attention = load("code/ch08/attention.py").attention
rng = np.random.default_rng(4)
q, k, v = [rng.normal(size=(2, 3, 5, 4)) for _ in range(3)]
output, weights = attention(q, k, v, causal=True)
assert output.shape == q.shape
assert np.all(weights[..., np.triu_indices(5, 1)[0], np.triu_indices(5, 1)[1]] == 0)
np.testing.assert_allclose(weights.sum(-1), 1)
permutation = np.array([3, 1, 4, 0, 2])
full, _ = attention(q, k, v)
permuted, _ = attention(
    q[..., permutation, :], k[..., permutation, :], v[..., permutation, :]
)
np.testing.assert_allclose(permuted, full[..., permutation, :], atol=1e-12)
try:
    attention(np.ones((1, 4)), np.ones((4, 4)), np.ones((4, 2)), causal=True)
except ValueError:
    pass
else:
    raise AssertionError("rectangular causal calls require explicit offset")
rope = load("code/ch09/rope.py").rope
integer_input = np.array([[1, 0, 1, 0]])
np.testing.assert_allclose(np.linalg.norm(rope(integer_input, [1])), np.sqrt(2))
try:
    rope(np.ones((1, 3)), [0])
except ValueError:
    pass
else:
    raise AssertionError("odd RoPE width must fail")
fixed = rng.normal(size=(5, 4))
np.testing.assert_allclose(
    np.linalg.norm(rope(fixed, np.arange(5)), axis=1), np.linalg.norm(fixed, axis=1)
)
q, k = rng.normal(size=(2, 1, 4))
q, k = np.repeat(q, 5, axis=0), np.repeat(k, 5, axis=0)
np.testing.assert_allclose(
    rope(q, np.arange(5)) @ rope(k, np.arange(5)).T,
    rope(q, np.arange(5) + 20) @ rope(k, np.arange(5) + 20).T,
    atol=1e-12,
)
sampler = load("code/ch11/sampling.py")
for p in (0.0001, 0.5, 1.0):
    token = sampler.top_p_sample(np.array([1000.0, 0.0, -1000.0]), p=p, rng=rng)
    assert token == 0

bpe = load("code/ch06/bpe.py")
for value in ("नमस्ते", "é", "e\u0301", "👩\u200d💻", " \n\tcode()", "<|endoftext|>"):
    data = value.encode("utf-8")
    assert bpe.decode_bytes(bpe.encode_bytes(data)) == data
assert bpe.decode_bytes(bpe.encode_bytes(b"\xff\xfe\x00")) == b"\xff\xfe\x00"
print(
    "Foundation checks passed: regression fit, cosine, stable probabilities, XOR, masking, batched attention, RoPE, sampling and byte round trips."
)
print(
    "Frozen corpus SHA-256:",
    hashlib.sha256((ROOT / "code/ch06/corpus.txt").read_bytes()).hexdigest(),
)
from tiny_decoder import gradient_check

print("Tiny decoder gradient check maximum relative error:", gradient_check())
