"""Chapter 14 arithmetic: LoRA parameter count and memory for Llama 3 8B (config from Chapter 10), soft targets for distillation."""

import numpy as np

PSI8 = 8_030_261_248
GB = 1e9
D, FF, KV, L = (
    4096,
    14336,
    1024,
    32,
)  # width, feed-forward width, key/value width, blocks


def lora_params(r):  # adapters on every linear layer of every block
    shapes = [
        (D, D),
        (D, KV),
        (D, KV),
        (D, D),
        (D, FF),
        (D, FF),
        (FF, D),
    ]  # q, k, v, o, gate, up, down
    return L * sum(r * (i + o) for i, o in shapes)


def full_state():
    return PSI8 * 16


def lora_state(r):
    return (
        PSI8 * 2 + lora_params(r) * 16
    )  # frozen 16-bit weights + full state of the adapters only


def qlora_state(r):
    return (
        PSI8 * 0.5 + lora_params(r) * 16
    )  # 4-bit frozen weights (constants not counted)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def soft_targets(logits, T):
    return softmax(np.asarray(logits) / T)


if __name__ == "__main__":
    print(
        lora_params(16),
        lora_params(16) / PSI8,
        full_state() / GB,
        lora_state(16) / GB,
        qlora_state(16) / GB,
    )
    z = [6.0, 3.8, 3.0, 2.5, 1.5, 0.5]
    print(np.round(soft_targets(z, 1), 3), np.round(soft_targets(z, 4), 3))
