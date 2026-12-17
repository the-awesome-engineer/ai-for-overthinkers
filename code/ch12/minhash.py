from hashlib import md5


def shingles(text, n=5):  # every run of n words
    w = text.lower().split()
    return {" ".join(w[i : i + n]) for i in range(len(w) - n + 1)}


def signature(sh, k=112):  # minimum of each of k hashes
    h = lambda i, s: int(md5(f"{i}{s}".encode()).hexdigest(), 16)
    return [min(h(i, s) for s in sh) for i in range(k)]


def is_candidate(a, b, r=8):  # 8 equal hashes in a bucket
    return any(a[i : i + r] == b[i : i + r] for i in range(0, len(a), r))


def match_prob(s, r=8, b=14):  # chance of a matching bucket
    return 1 - (1 - s**r) ** b


if __name__ == "__main__":
    a = "the quick brown fox jumps over the lazy dog near the river bank today"
    b = "the quick brown fox jumps over the lazy cat near the river bank today"
    sa, sb = shingles(a), shingles(b)
    ga, gb = signature(sa), signature(sb)
    print(len(sa), len(sb), len(sa & sb), len(sa | sb))
    print(
        "exact",
        round(len(sa & sb) / len(sa | sb), 3),
        "estimate",
        round(sum(x == y for x, y in zip(ga, gb)) / 112, 3),
        "candidate",
        is_candidate(ga, gb),
    )
