import re
from collections import Counter

text = open("code/ch06/corpus.txt", encoding="utf-8").read()


def merge(vocab, a, b):
    new = {}
    for w, n in vocab.items():
        out, i = [], 0
        while i < len(w):
            if w[i : i + 2] == (a, b):
                out.append(a + b)
                i += 2
            else:
                out.append(w[i])
                i += 1
        new[tuple(out)] = n
    return new


words = Counter(re.findall(r" ?\S+|\s", text))  # keep standalone whitespace too
vocab = {tuple(bytes([b]) for b in w.encode()): n for w, n in words.items()}
merges = []
for step in range(2000):
    pairs = Counter()
    for w, n in vocab.items():
        for p in zip(w, w[1:]):
            pairs[p] += n
    (a, b), _ = pairs.most_common(1)[0]
    merges.append((a, b))
    vocab = merge(vocab, a, b)


def encode(word):
    w = {tuple(bytes([b]) for b in word.encode()): 1}
    for a, b in merges:
        w = merge(w, a, b)
    return [t.decode(errors="replace") for t in next(iter(w))]


def encode_bytes(data):
    """Lossless token bytes, including pieces that split a UTF-8 code point.

    Training uses the pre-tokenization above. This helper encodes one segment.
    Literal special-token spellings are ordinary bytes in this toy tokenizer.
    """
    pieces = {tuple(bytes([value]) for value in data): 1}
    for left, right in merges:
        pieces = merge(pieces, left, right)
    return list(next(iter(pieces)))


def decode_bytes(pieces):
    return b"".join(pieces)
