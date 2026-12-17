"""Chapter 13: where training memory goes. Bytes per parameter follow ZeRO (Rajbhandari et al. 2020, Sec. 3.1); activations follow Korthikanti et al. 2022, Eq. 1."""

PSI8 = 8_030_261_248  # Llama 3 8B parameters (Chapter 10)
GB = 1e9


def state_bytes(psi, weights=2, grads=2, master=4, m=4, v=4):
    return psi * (weights + grads + master + m + v)


def zero_bytes(
    psi, nd, stage
):  # per-GPU bytes for model states; stage 0 = plain data parallel
    k = 12
    return {
        0: 2 * psi + 2 * psi + k * psi,
        1: 4 * psi + k * psi / nd,
        2: 2 * psi + 14 * psi / nd,
        3: 16 * psi / nd,
    }[stage]


def act_per_layer(
    s, b, h, a, flash=False
):  # GPT-style layer, 16-bit, no model parallelism
    return s * b * h * (34 + (0 if flash else 5 * a * s / h))


def bubble(p, m):
    return (p - 1) / m  # idle time relative to useful time (Narayanan et al. 2021)


def step_seconds(tokens, params, gpus, flops_per_gpu):
    return 6 * params * tokens / (gpus * flops_per_gpu)


if __name__ == "__main__":
    print("states GB", state_bytes(PSI8) / GB)
    for st in range(4):
        print("stage", st, zero_bytes(PSI8, 8, st) / GB)
    L = 32
    print(
        "acts GB",
        L * act_per_layer(8192, 1, 4096, 32) / GB,
        L * act_per_layer(8192, 1, 4096, 32, True) / GB,
        L * 2 * 8192 * 4096 / GB,
    )
