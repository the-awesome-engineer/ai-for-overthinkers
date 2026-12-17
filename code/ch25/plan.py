import numpy as np

GOAL, WALL, R = np.array([1.0, 1.0]), np.array([0.5, 0.5]), 0.3


def rollout(p, acts):  # world model
    return p + np.cumsum(acts, axis=1)


def plan(p, rng, n=500, horizon=10):
    v = rng.uniform(-0.2, 0.2, (n, 2, 1, 2))  # two moves each
    acts = np.repeat(v, horizon // 2, axis=2).reshape(n, horizon, 2)
    path = rollout(p, acts)
    dist = np.linalg.norm(path - GOAL, axis=2).mean(axis=1)
    hit = (np.linalg.norm(path - WALL, axis=2) < R).any(axis=1)
    cost = dist + 10 * hit
    return acts[cost.argmin()][0], acts, cost


def run(seed=0, steps=25, n=500):
    rng = np.random.default_rng(seed)
    p = np.zeros(2)
    trail = [p.copy()]
    for _ in range(steps):
        a, _, _ = plan(p, rng, n=n)
        p = p + a
        trail.append(p.copy())
    return np.array(trail)


def evaluate(
    n, seeds=8
):  # runs that get within 0.1 of the goal, and runs that touch the wall
    got, hit, steps = 0, 0, []
    for s in range(seeds):
        t = run(s, n=n)
        d = np.linalg.norm(t - GOAL, axis=1)
        hit += bool((np.linalg.norm(t - WALL, axis=1) < R).any())
        if (d < 0.1).any():
            got += 1
            steps.append(int((d < 0.1).argmax()))
    return got, hit, steps


if __name__ == "__main__":
    for n in (5, 20, 100, 500):
        print(n, *evaluate(n))
