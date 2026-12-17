import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])


def loss_grad(P):
    W1, b1, W2, b2 = P
    h = np.tanh(X @ W1 + b1)
    p = 1 / (1 + np.exp(-(h @ W2 + b2)))
    dz = 2 * (p - y) / len(X) * p * (1 - p)
    dh = dz @ W2.T * (1 - h**2)
    return np.mean((p - y) ** 2), [X.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0)], p


rng = np.random.default_rng(1)
P = [rng.normal(size=(2, 4)), np.zeros(4), rng.normal(size=(4, 1)), np.zeros(1)]
for step in range(2001):
    loss, grads, p = loss_grad(P)
    for parameter, gradient in zip(P, grads):
        parameter -= 0.5 * gradient
print(p.round(2).ravel())


def check_gradient(epsilon=1e-5):
    rng = np.random.default_rng(23)
    params = [rng.normal(0, 0.2, shape) for shape in ((2, 4), (4,), (4, 1), (1,))]
    gradients = loss_grad(params)[1]
    errors = []
    for param, grad in zip(params, gradients):
        for index in np.ndindex(param.shape):
            old = param[index]
            param[index] = old + epsilon
            upper = loss_grad(params)[0]
            param[index] = old - epsilon
            lower = loss_grad(params)[0]
            param[index] = old
            numeric = (upper - lower) / (2 * epsilon)
            errors.append(abs(numeric - grad[index]))
    assert max(errors) < 1e-8, max(errors)
    return max(errors)


if __name__ == "__main__":
    print("XOR gradient max absolute error", check_gradient())
