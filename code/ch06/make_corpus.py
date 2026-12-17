"""Generate the original synthetic teaching corpus.

Run from the repository root. Output uses UTF-8 and LF on every platform.
The generator and its generated text are covered by the companion MIT license.
"""

from pathlib import Path
import hashlib
import itertools
import json


def synthetic_text():
    topics = (
        ("gradient", "descent", "slope", "update", "parameter"),
        ("error", "squared", "loss", "prediction", "residual"),
        ("planet", "orbit", "distance", "year", "period"),
        ("vector", "coordinate", "direction", "angle", "component"),
        ("token", "byte", "letter", "word", "boundary"),
        ("network", "layer", "activation", "weight", "backpropagation"),
    )
    lines = []
    for i in range(1200):
        group = topics[i % len(topics)]
        a, b, c, d, e = group
        lines.append(
            f"Sample {i:04d}: the {a} and the {b} describe a {c}. "
            f"We compare the {d} with the {e} in trial {(i * 37) % 997:03d}. "
            f"A small {a} changes the {b}; a large {c} changes the {d}."
        )
    # Unrelated invented identifiers keep this small experiment varied enough
    # for 2,000 merges; the corpus makes no scientific or historical claims.
    for i, syllables in enumerate(
        itertools.product(("ba", "de", "fi", "lo", "mu", "ra"), repeat=4)
    ):
        lines.append(
            f'Record {i:04d} names the fictional item {"".join(syllables)} in a quiet garden.'
        )
    lines += ["UTF-8 samples: café, naïve, नमस्ते, 你好, Привет."]
    return "\n".join(lines) + "\n"


def main():
    target = Path(__file__).with_name("corpus.txt")
    data = synthetic_text().encode("utf-8")
    target.write_bytes(data)
    print(json.dumps({"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}))


if __name__ == "__main__":
    main()
