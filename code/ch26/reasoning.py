"""Chapter 26: voting, verifier best-of-n and the group-relative advantage (toy models, made-up parameters)."""

import numpy as np


def group_advantage(r):  # reward vs. the group
    r = np.asarray(r, float)
    s = r.std()
    return np.zeros_like(r) if s == 0 else (r - r.mean()) / s


def vote_acc(p, n, wrong=4, trials=40000, seed=0):
    """Majority vote over n samples; each is right with prob p, else one of `wrong` wrong answers uniformly."""
    rng = np.random.default_rng(seed)
    a = np.where(
        rng.random((trials, n)) < p, 0, rng.integers(1, wrong + 1, (trials, n))
    )
    cnt = np.apply_along_axis(lambda x: np.bincount(x, minlength=wrong + 1), 1, a)
    top = cnt.max(1, keepdims=True)
    tied = cnt == top
    return float((tied[:, 0] / tied.sum(1)).mean())  # ties split evenly


def best_of_n_acc(p, n, d, trials=40000, seed=0):
    """Verifier score = d * correct + N(0,1) noise; take the highest-scored sample."""
    rng = np.random.default_rng(seed)
    ok = rng.random((trials, n)) < p
    return float(
        np.take_along_axis(
            ok, (d * ok + rng.standard_normal((trials, n))).argmax(1)[:, None], 1
        ).mean()
    )


def binom_majority(
    p, n
):  # two answers only: chance that the right one gets most of n (odd) votes
    from math import comb

    return sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))


if __name__ == "__main__":
    print(
        group_advantage([1, 0, 0, 1]),
        group_advantage([1, 0, 0, 0]),
        group_advantage([0, 0, 0, 0]),
    )
    print(binom_majority(0.6, 5), [round(vote_acc(0.3, n), 2) for n in (1, 5, 25, 125)])
    print([round(best_of_n_acc(0.3, n, 2.0), 2) for n in (1, 5, 25, 125)])
