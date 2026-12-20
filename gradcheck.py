import numpy as np
from model import SpiralNet
from data import make_spirals, make_sine

def grad_check(net, X, y, eps=1e-5):
    def loss_value():
        return net.loss(y, net.forward(X))

    net.forward(X)
    net.backward(y)

    params = {"W1": net.W1, "W2": net.W2, "W3": net.W3,
              "b1": net.b1, "b2": net.b2, "b3": net.b3}

    for name, p in params.items():
        analytic = net.grads[name]
        numeric = np.zeros_like(p)
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + eps
            L_plus = loss_value()
            p[idx] = old - eps
            L_minus = loss_value()
            p[idx] = old
            numeric[idx] = (L_plus - L_minus) / (2 * eps)
        rel = np.linalg.norm(analytic - numeric) / (
            np.linalg.norm(analytic) + np.linalg.norm(numeric) + 1e-12)
        print(f"  {name} {rel:.3e}")


if __name__ == "__main__":
    print("classification")
    X, y = make_spirals(n_per_class=20, seed=0)
    grad_check(SpiralNet(input_dim=2, hidden=8, seed=0), X, y)

    print("regression")
    X, y = make_sine(n=20, seed=0)
    grad_check(SpiralNet(input_dim=1, hidden=8, task="regression", seed=0), X, y)