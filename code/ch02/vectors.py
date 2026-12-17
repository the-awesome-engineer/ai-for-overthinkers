import numpy as np

listeners = {
    "Ana": [9, 1],
    "Ben": [8, 3],
    "Chen": [2, 9],
    "Dee": [3, 8],
    "Eli": [3.6, 0.4],
}


def cosine(u, v):
    denominator = np.linalg.norm(u) * np.linalg.norm(v)
    if denominator == 0:
        raise ValueError("Cosine similarity requires two nonzero vectors")
    return u @ v / denominator


ana = np.array(listeners["Ana"])
for name, taste in listeners.items():
    v = np.array(taste)
    print(f"{name:5} dot {ana @ v:5.1f}  cos {cosine(ana, v):.3f}")
shear = np.array([[1, 0.8], [0, 1]])  # a matrix
print(shear @ np.array([1, 2]))
