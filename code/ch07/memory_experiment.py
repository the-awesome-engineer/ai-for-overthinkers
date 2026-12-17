"""Seeded first-bit memory experiment with manual BPTT (NumPy, CPU).

Run from the book root. Writes results.json and results-manifest.json beside this
file only after every run finishes. The GRU convention is h=(1-z)*old+z*candidate.
"""

import argparse
import json
from pathlib import Path
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def initialize(kind, seed):
    rng = np.random.default_rng(seed)
    hidden = 14 if kind == "rnn" else 8
    names = ("n",) if kind == "rnn" else ("r", "z", "n")
    p = {"readout": rng.normal(0, 0.1, (hidden, 1)), "bias": np.zeros(1)}
    for name in names:
        p["W" + name] = rng.normal(0, 1 / np.sqrt(hidden), (1, hidden))
        p["U" + name] = rng.normal(0, 1 / np.sqrt(hidden), (hidden, hidden))
        p["b" + name] = np.full(
            hidden, -2.0 if kind == "gru_open" and name == "z" else 0.0
        )
    return p


def forward(x, p, kind):
    h = np.zeros((len(x), len(p["readout"])))
    states = []
    for step in range(x.shape[1]):
        token, old = x[:, step : step + 1], h
        if kind == "rnn":
            h = np.tanh(token @ p["Wn"] + old @ p["Un"] + p["bn"])
            states.append((token, old, h))
        else:
            r = sigmoid(token @ p["Wr"] + old @ p["Ur"] + p["br"])
            z = sigmoid(token @ p["Wz"] + old @ p["Uz"] + p["bz"])
            candidate = np.tanh(token @ p["Wn"] + (r * old) @ p["Un"] + p["bn"])
            h = (1 - z) * old + z * candidate
            states.append((token, old, h, r, z, candidate))
    return h @ p["readout"] + p["bias"], states


def loss_gradients(x, target, p, kind):
    logits, states = forward(x, p, kind)
    loss = np.mean(np.logaddexp(0, logits) - target * logits)
    g = {name: np.zeros_like(value) for name, value in p.items()}
    dz = (sigmoid(logits) - target) / len(x)
    g["readout"] = states[-1][2].T @ dz
    g["bias"] = dz.sum(0)
    dh = dz @ p["readout"].T
    for saved in reversed(states):
        token, old, h = saved[:3]
        if kind == "rnn":
            dn = dh * (1 - h * h)
            g["Wn"] += token.T @ dn
            g["Un"] += old.T @ dn
            g["bn"] += dn.sum(0)
            dh = dn @ p["Un"].T
        else:
            r, z, candidate = saved[3:]
            dn = dh * z * (1 - candidate * candidate)
            dupdate = dh * (candidate - old) * z * (1 - z)
            dr_old = dn @ p["Un"].T
            dreset = dr_old * old * r * (1 - r)
            g["Wn"] += token.T @ dn
            g["Un"] += (r * old).T @ dn
            g["bn"] += dn.sum(0)
            for name, derivative in (("r", dreset), ("z", dupdate)):
                g["W" + name] += token.T @ derivative
                g["U" + name] += old.T @ derivative
                g["b" + name] += derivative.sum(0)
            dh = dh * (1 - z) + dr_old * r + dreset @ p["Ur"].T + dupdate @ p["Uz"].T
    return float(loss), g


def gradient_check(kind):
    p = initialize(kind, 0)
    x = np.array([[1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]])
    target = (x[:, :1] + 1) / 2
    _, gradient = loss_gradients(x, target, p, kind)
    maximum = 0.0
    for name, value in p.items():
        original = value.flat[0]
        value.flat[0] = original + 1e-5
        plus, _ = loss_gradients(x, target, p, kind)
        value.flat[0] = original - 1e-5
        minus, _ = loss_gradients(x, target, p, kind)
        value.flat[0] = original
        numerical = (plus - minus) / 2e-5
        error = abs(numerical - gradient[name].flat[0]) / max(
            1e-7, abs(numerical) + abs(gradient[name].flat[0])
        )
        maximum = max(maximum, error)
    assert maximum < 1e-4, (kind, maximum)
    return maximum


def train(kind, gap, seed, steps):
    p = initialize(kind, seed)
    first = {name: np.zeros_like(value) for name, value in p.items()}
    second = {name: np.zeros_like(value) for name, value in p.items()}
    rng = np.random.default_rng(1000 + seed)
    for step in range(1, steps + 1):
        x = rng.choice([-1.0, 1.0], (32, gap + 1))
        target = (x[:, :1] + 1) / 2
        _, gradient = loss_gradients(x, target, p, kind)
        norm = np.sqrt(sum(np.sum(g * g) for g in gradient.values()))
        scale = min(1.0, 1 / max(norm, 1e-12))
        for name, value in p.items():
            grad = gradient[name] * scale
            first[name] = 0.9 * first[name] + 0.1 * grad
            second[name] = 0.999 * second[name] + 0.001 * grad * grad
            value -= (
                0.003
                * (first[name] / (1 - 0.9**step))
                / (np.sqrt(second[name] / (1 - 0.999**step)) + 1e-8)
            )
    test = np.random.default_rng(2000 + seed).choice([-1.0, 1.0], (1000, gap + 1))
    logits, _ = forward(test, p, kind)
    accuracy = float(np.mean((logits > 0) == (test[:, :1] > 0)))
    return accuracy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    results = {}
    checks = {}
    for kind in ("rnn", "gru", "gru_open"):
        checks[kind] = gradient_check(kind)
        results[kind] = {}
        for gap in (5, 10, 20, 40):
            values = [train(kind, gap, seed, args.steps) for seed in range(5)]
            results[kind][str(gap)] = values
            print(kind, gap, values, flush=True)
    folder = Path(__file__).parent
    (folder / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "generator": "code/ch07/memory_experiment.py",
        "seeds": list(range(5)),
        "steps": args.steps,
        "batch": 32,
        "optimizer": "Adam",
        "lr": 0.003,
        "betas": [0.9, 0.999],
        "gradient_clip_norm": 1.0,
        "test_sequences": 1000,
        "parameters": {
            kind: sum(v.size for v in initialize(kind, 0).values()) for kind in results
        },
        "gradient_check_relative_errors": checks,
        "task": "predict first independent fair bit after gap distractor bits",
    }
    (folder / "results-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
