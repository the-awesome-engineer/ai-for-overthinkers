"""Chapter 15: the small calculations behind policy gradient, reward models, PPO, DPO and the memory bill."""

import numpy as np


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def expected_grad(
    p, r
):  # d E[reward] / d logit_i = p_i (r_i - baseline), baseline = E[r]
    p, r = np.asarray(p, float), np.asarray(r, float)
    return p * (r - p @ r)


def pg_step(p, r, lr=1.0):
    return softmax(np.log(p) + lr * expected_grad(p, r))


def bt_loss(r_win, r_lose):
    return -np.log(sigmoid(r_win - r_lose))  # reward-model loss on one pair


def ppo_term(ratio, adv, eps=0.2):
    return min(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)


def dpo_loss(lr_win, lr_lose, beta=0.1):  # lr_* = log pi(y|x) - log pi_ref(y|x)
    return -np.log(sigmoid(beta * (lr_win - lr_lose)))


def dpo_weight(lr_win, lr_lose, beta=0.1):
    return sigmoid(-beta * (lr_win - lr_lose))


def pairs(k):
    return k * (k - 1) // 2


def bytes_per_param(policy=16, value=0, ref=2, reward=2):
    return policy + value + ref + reward  # state only


if __name__ == "__main__":
    p = np.array([0.5, 0.3, 0.2])
    r = np.array([1.0, 0.0, 0.0])
    print(expected_grad(p, r), np.round(pg_step(p, r), 3))
    q = p
    for _ in range(10):
        q = pg_step(q, r)
    print(np.round(q, 3))
    print(
        round(bt_loss(1.2, 0.4), 3), round(float(sigmoid(0.8)), 3), pairs(4), pairs(9)
    )
    print(
        ppo_term(1.5, 1.0), ppo_term(1.5, -1.0), ppo_term(0.5, 1.0), ppo_term(0.5, -1.0)
    )
    print(
        round(dpo_loss(0, 0), 3),
        round(dpo_loss(1.5, -0.5), 3),
        round(dpo_weight(1.5, -0.5), 3),
        round(dpo_weight(0, 0), 3),
    )
    psi = 8_030_261_248
    print(
        bytes_per_param(16, 16) * psi / 1e9,
        bytes_per_param(16, 0) * psi / 1e9,
        bytes_per_param(16, 0, 2, 0) * psi / 1e9,
    )
