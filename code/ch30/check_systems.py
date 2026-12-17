"""Numerical and policy regression checks for Chapters 22–31.

Run from the book root with python code/ch30/check_systems.py.
"""

import importlib.util
from math import comb, e
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load(chapter, name):
    path = ROOT / "code" / f"ch{chapter}" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raises_value_error(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError("Expected ValueError")


clip = load(22, "clip")
loss, logits = clip.clip_loss(clip.IMG, clip.TXT)
assert abs(loss - 0.132) < 0.001
assert np.isfinite(clip.softmax_ce(logits + 10000, np.arange(3)))
raises_value_error(clip.norm, np.zeros((2, 2)))
raises_value_error(clip.clip_loss, clip.IMG, clip.TXT, 0)
print("Ch22 symmetric contrastive loss, stability and normalization passed")

diffusion = load(23, "diffusion")
assert np.all((diffusion.ABAR > 0) & (diffusion.ABAR <= 1))
assert np.all(np.diff(diffusion.ABAR) <= 0)
a = np.sqrt(0.5)
x0, noise = 0.8, -0.6
xt = a * x0 + a * noise
velocity = a * noise - a * x0
assert np.allclose([a * xt - a * velocity, a * xt + a * velocity], [x0, noise])
print("Ch23 schedule and velocity inversion passed")

flow = load(24, "flow")
assert np.isfinite(flow.v_ideal(np.array([[100.0, 100.0]]), 0.99, flow.RING)).all()
raises_value_error(flow.euler, flow.RING, 0)
euler_error = abs((1 + 1 / 10) ** 10 - e)
midpoint_error = abs((1 + 1 / 5 + (1 / 5) ** 2 / 2) ** 5 - e)
assert midpoint_error < euler_error
print(
    "Ch24 finite extreme-field weights and equal-budget ODE errors",
    euler_error,
    midpoint_error,
)

assert np.isclose(256 * 0.5**2, 64)
assert np.isclose((0.10 - 0.08) * 10, 0.20)
assert np.isclose(1 - (1 - 0.3) ** 5, 0.83193)
assert np.isclose(comb(3, 2) * 0.7**2 * 0.3 + 0.7**3, 0.784)
print("Ch25–26 loss, accumulated model error and binomial examples passed")

serving = load(29, "serving")
assert serving.quant_error(np.zeros(128), group=64) == 0
assert serving.tokens_per_step(1, 4) == 5
assert serving.tokens_per_step(0, 4) == 1
assert np.isclose(serving.tokens_per_step(0.8, 4), 3.3616)
p = np.array([0.5, 0.3, 0.15, 0.05])
q = np.ones(4) / 4
rng = np.random.default_rng(42)
draws = (
    np.bincount([serving.speculate(p, q, rng) for _ in range(100000)], minlength=4)
    / 100000
)
assert np.max(np.abs(draws - p)) < 0.01
assert np.array_equal(
    [serving.speculate(p, p, rng) >= 0 for _ in range(100)], np.ones(100, dtype=bool)
)
print("Ch29 residual-sampling frequencies", draws.tolist())

evals = load(30, "evals")
for n in range(1, 12):
    for c in range(n + 1):
        for k in range(1, n + 1):
            value = evals.pass_at_k(n, c, k)
            assert 0 <= value <= 1
            assert np.isclose(evals.pass_at_k(n, c, 1), c / n)
for args in ((0, 0, 1), (10, 11, 1), (10, 1, 0), (10, 1, 11)):
    raises_value_error(evals.pass_at_k, *args)
assert 0 < evals.wilson(0, 10)[1] < 1
assert evals.wilson(10, 10)[0] < 1
print(
    "Ch30 SE, 95% Wald half-width, Wilson",
    evals.se(137 / 164, 164),
    1.96 * evals.se(137 / 164, 164),
    evals.wilson(137, 164),
)


def product_ig(base, point, steps=10000):
    delta = point - base
    alpha = (np.arange(steps) + 0.5) / steps
    path = base + alpha[:, None] * delta
    gradient = path[:, ::-1]
    return delta * gradient.mean(axis=0)


assert np.allclose(product_ig(np.array([0.0, 0.0]), np.array([2.0, 3.0])), [3, 3])
assert np.allclose(product_ig(np.array([1.0, 1.0]), np.array([2.0, 3.0])), [2, 3])
assert abs(1 - 0.05 ** (1 / 200) - 0.01487) < 0.0001
print(
    "Ch31 attribution completeness, baseline dependence and exact zero-failure bound passed"
)
print("All systems numerical regression checks passed")
