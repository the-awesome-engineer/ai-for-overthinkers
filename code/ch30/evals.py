"""Chapter 30: pass@k, error bars, paired comparison, sample sizes and the Bradley-Terry scale."""

from math import comb, sqrt, log, log10, ceil


def pass_at_k(n, c, k):
    if any(type(value) is not int for value in (n, c, k)):
        raise ValueError("n, c and k must be integers")
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("Require 0 <= c <= n and 1 <= k <= n")
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)


def wilson(successes, n, z=1.96):
    if n <= 0 or not 0 <= successes <= n or z <= 0:
        raise ValueError("Require n > 0, 0 <= successes <= n and z > 0")
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return center - half, center + half


def se(p, n):
    return sqrt(
        p * (1 - p) / n
    )  # standard error of an accuracy measured on n questions


def paired_se(b, c, n):
    return (
        sqrt(b + c - (b - c) ** 2 / n) / n
    )  # b: only A right, c: only B right, n questions


def needed_n(p, half):  # questions needed for a 95% interval of +/- half
    return ceil(1.96**2 * p * (1 - p) / half**2)


def elo_gap(p):
    return 400 * log10(p / (1 - p))  # rating gap implied by a win probability


if __name__ == "__main__":
    print(
        pass_at_k(10, 3, 1), round(pass_at_k(10, 3, 5), 4), round(1 - (1 - 0.3) ** 5, 4)
    )
    n = 164
    pa, pb = 137 / n, 142 / n
    print(
        round(pa, 3),
        round(pb, 3),
        round(se(pa, n), 4),
        round(se(pb, n), 4),
        round(1.96 * se(pa, n), 3),
    )
    print(
        round(sqrt(se(pa, n) ** 2 + se(pb, n) ** 2), 4),
        round(paired_se(7, 12, n), 4),
        round((pb - pa) / paired_se(7, 12, n), 2),
    )
    print(
        needed_n(0.8, 0.05),
        needed_n(0.8, 0.03),
        needed_n(0.8, 0.01),
        round(elo_gap(0.7)),
        round(log(7 / 3), 3),
    )
