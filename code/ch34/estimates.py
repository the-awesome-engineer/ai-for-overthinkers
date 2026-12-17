"""Recompute appendix estimates and check stable probability identities."""

import json
import math


def logsumexp(values):
    maximum = max(values)
    return maximum + math.log(sum(math.exp(x - maximum) for x in values))


def main():
    parameters = 8.03e9
    peak = 989e12
    utilization = 0.4
    tokens = 15e12
    cache_per_token = 2 * 32 * 8 * 128 * 2
    compute = 6 * parameters * tokens
    loss = logsumexp([1000, 1001, 1002]) - 1002
    assert abs(loss - 0.4076059644) < 1e-9
    assert cache_per_token == 131072
    assert math.isclose(137 / 164, 0.8353658536585366)
    values = {
        "weight_GB": 2 * parameters / 1e9,
        "weight_GiB": 2 * parameters / 2**30,
        "cache_bytes_per_token": cache_per_token,
        "eight_request_cache_GB": cache_per_token * 4096 * 8 / 1e9,
        "eight_request_cache_GiB": cache_per_token * 4096 * 8 / 2**30,
        "training_FLOP": compute,
        "GPU_hours_assumed": compute / (peak * utilization * 3600),
        "decode_bandwidth_ceiling_tokens_per_second": 3.35e12 / (2 * parameters),
        "stable_cross_entropy_nats": loss,
        "adaptation_step_FLOP": 6 * parameters * 1000,
        "adaptation_step_seconds_assumed": 6 * parameters * 1000 / 3.96e14,
    }
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
