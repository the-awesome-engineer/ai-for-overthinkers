import numpy as np

sig = lambda z: 1 / (1 + np.exp(-z))


def rnn_step(x, h, W, U, b):
    return np.tanh(x @ W + h @ U + b)


def gru_step(x, h, P):
    z = sig(x @ P["Wz"] + h @ P["Uz"] + P["bz"])
    r = sig(x @ P["Wr"] + h @ P["Ur"] + P["br"])
    n = np.tanh(x @ P["Wn"] + (r * h) @ P["Un"] + P["bn"])
    return (1 - z) * h + z * n
