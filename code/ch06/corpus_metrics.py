"""Recompute the corpus-dependent Chapter 6 and 19 teaching measurements."""

from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "code/ch19"))
import bpe
from units import train, entropies, patches, next_byte_probs


def metrics():
    data = (ROOT / "code/ch06/corpus.txt").read_bytes()
    text = data.decode("utf-8")
    vocab = {tuple(bytes([v]) for v in w.encode()): n for w, n in bpe.words.items()}
    counts = {0: sum(len(w) * n for w, n in vocab.items())}
    for i, (a, b) in enumerate(bpe.merges, 1):
        vocab = bpe.merge(vocab, a, b)
        if i in (500, 2000):
            counts[i] = sum(len(w) * n for w, n in vocab.items())
    # The teaching regex excludes linebreaks; report the segment-byte denominator
    # explicitly instead of confusing it with total file bytes.
    cut = int(len(data) * 0.9)
    model = train(data[:cut])
    held = data[cut:]
    H = entropies(model, held)
    nll = np.mean(
        [
            -np.log2(next_byte_probs(model, held[max(0, i - 4) : i])[v])
            for i, v in enumerate(held)
        ]
    )
    sample = held[:38]
    hs = H[:38]
    words = re.findall(r"[a-z]+", text.lower())
    common = Counter(words)
    names = sorted(w for w, n in common.items() if n >= 3)
    lookup = {w: i for i, w in enumerate(names)}
    co = np.zeros((len(names), len(names)))
    for i, w in enumerate(words):
        if w not in lookup:
            continue
        for j in range(max(0, i - 4), min(len(words), i + 5)):
            if j != i and words[j] in lookup:
                co[lookup[w], lookup[words[j]]] += 1
    total = co.sum()
    row = co.sum(1, keepdims=True)
    col = co.sum(0, keepdims=True)
    ppmi = np.maximum(
        0, np.log(np.maximum(co, 1e-30) * total / np.maximum(row * col, 1e-30))
    )
    u, s, _ = np.linalg.svd(ppmi, full_matrices=False)
    dim = min(50, len(s))
    embeddings = u[:, :dim] * np.sqrt(s[:dim])
    embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-15)
    neighbors = {}
    for w in ("gradient", "error", "planet", "vector"):
        similarities = embeddings @ embeddings[lookup[w]]
        neighbors[w] = [
            (names[j], float(similarities[j]))
            for j in np.argsort(-similarities)
            if names[j] != w
        ][:4]
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "file_bytes": len(data),
        "characters": len(text),
        "distinct_characters": len(set(text)),
        "word_count": len(text.split()),
        "distinct_words": len(set(text.split())),
        "segment_bytes": counts[0],
        "tokens_500": counts[500],
        "tokens_2000": counts[2000],
        "bytes_per_token_500": counts[0] / counts[500],
        "bytes_per_token_2000": counts[0] / counts[2000],
        "first_merges": [
            (a.decode(errors="replace"), b.decode(errors="replace"))
            for a, b in bpe.merges[:4]
        ],
        "encoded": {
            w: bpe.encode(w)
            for w in (
                " gradient",
                " backpropagation",
                " unbelievably",
                " strawberry",
                " 1234567",
            )
        },
        "embedding_words": len(words),
        "embedding_dimensions": dim,
        "neighbors": neighbors,
        "train_bytes": cut,
        "heldout_bytes": len(held),
        "mean_entropy": float(H.mean()),
        "heldout_NLL_bits": float(nll),
        "bytes_per_patch_2_5": len(held) / len(patches(H, 2.5)),
        "bytes_per_patch_3_5": len(held) / len(patches(H, 3.5)),
        "sample": sample.decode("utf-8"),
        "sample_patches": len(patches(hs, 2.5)),
    }


if __name__ == "__main__":
    print(json.dumps(metrics(), indent=2, ensure_ascii=False))
