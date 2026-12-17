import numpy as np


def dft(x):
    """Dot product with a cosine and a sine at every frequency."""
    n = len(x)
    t = np.arange(n)
    out = []
    for k in range(n // 2 + 1):
        c = (x * np.cos(2 * np.pi * k * t / n)).sum()
        s = (x * np.sin(2 * np.pi * k * t / n)).sum()
        edge = k == 0 or (n % 2 == 0 and k == n // 2)
        out.append(np.hypot(c, s) / n * (1 if edge else 2))
    return np.array(out)


def stft(x, sr=16000, win_ms=25, hop_ms=10, n_fft=512):
    w, h = int(sr * win_ms / 1000), int(sr * hop_ms / 1000)
    frames = [x[i : i + w] * np.hanning(w) for i in range(0, len(x) - w + 1, h)]
    return np.abs(np.fft.rfft(np.array(frames), n=n_fft, axis=1))


def hz_to_mel(f):
    return 2595 * np.log10(1 + f / 700)


def mel_to_hz(m):
    return 700 * (10 ** (m / 2595) - 1)


def mel_filters(n_mels=80, n_fft=512, sr=16000):
    edges = mel_to_hz(np.linspace(0, hz_to_mel(sr / 2), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / sr)
    f = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        lo, mid, hi = edges[i : i + 3]
        f[i] = np.clip(
            np.minimum((bins - lo) / (mid - lo), (hi - bins) / (hi - mid)), 0, None
        )
    return f


def ctc_collapse(frames, blank="_"):
    out, prev = [], None
    for c in frames:
        if c != prev and c != blank:
            out.append(c)
        prev = c
    return "".join(out)


def count_alignments(target, T, alphabet, blank="_"):
    from itertools import product

    return sum(
        ctc_collapse(p, blank) == target
        for p in product(list(alphabet) + [blank], repeat=T)
    )


def ctc_probability(probabilities, target, alphabet, blank="_"):
    """Tiny forward DP; probabilities are normalized time-by-symbol rows."""
    probabilities = np.asarray(probabilities, dtype=float)
    symbols = list(alphabet) + [blank]
    if probabilities.ndim != 2 or probabilities.shape[1] != len(symbols):
        raise ValueError("Expected one column per alphabet symbol plus blank")
    if np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Rows must be probability distributions")
    labels = [blank]
    for char in target:
        if char not in alphabet:
            raise ValueError("Target symbol outside alphabet")
        labels.extend([char, blank])
    state = np.zeros(len(labels))
    state[0] = 1
    for row in probabilities:
        new = np.zeros_like(state)
        for j, char in enumerate(labels):
            incoming = state[j] + (state[j - 1] if j else 0)
            if j > 1 and char != blank and char != labels[j - 2]:
                incoming += state[j - 2]
            new[j] = incoming * row[symbols.index(char)]
        state = new
    return float(state[-1] + (state[-2] if len(state) > 1 else 0))


def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = np.arange(len(h) + 1)
    if not r:
        raise ValueError("WER is undefined for an empty reference")
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(
                d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1])
            )
    return d[len(h)] / len(r)


def rvq(x, codebooks):
    """Residual quantisation: each stage encodes what the earlier ones missed."""
    idx, res = [], x
    for cb in codebooks:
        i = int(np.argmin(np.abs(cb - res)))
        idx.append(i)
        res = res - cb[i]
    return idx, x - res


if __name__ == "__main__":
    sr = 8000
    t = np.arange(64) / sr
    x = np.sin(2 * np.pi * 1000 * t) + 0.5 * np.sin(2 * np.pi * 3000 * t)
    print(np.round(dft(x), 2)[:12])
    print(ctc_collapse("hh_e_ll_lo"), count_alignments("ab", 4, "ab"))
    print(round(wer("the cat sat on the mat", "the cat sit on mat"), 3))
    print(rvq(0.73, [np.array([-1, -0.5, 0, 0.5, 1]), np.array([-0.25, 0, 0.25])]))
