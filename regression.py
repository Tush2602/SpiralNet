import numpy as np 
from data import make_sine
from model import SpiralNet
import matplotlib.pyplot as plt 

LR = 0.05
STEPS = 5000
NOISE = 0.2

def mse(pred, y):
    return float(np.mean((pred - y) ** 2))

def main():
    X, y = make_sine(noise=NOISE, seed=0)
    Xt, yt = make_sine(noise=NOISE, seed=1)

    # Baseline 1: always predict the training mean
    mean_pred = y.mean()
    mean_train = mse(np.full_like(y, mean_pred), y)
    mean_test = mse(np.full_like(yt, mean_pred), yt)

    # Baseline 2: linear regression via least squares (bias column added)
    A = np.hstack([X, np.ones((len(X), 1))])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)        # (2, 1)
    lin = lambda Z: np.hstack([Z, np.ones((len(Z), 1))]) @ coef
    lin_train, lin_test = mse(lin(X), y), mse(lin(Xt), yt)

    # SpiralNet in regression mode
    net = SpiralNet(input_dim=1, hidden=32, task="regression", seed=0, lr=LR)
    losses = []
    for i in range(STEPS + 1):
        P = net.forward(X)
        losses.append(net.loss(y, P))
        net.backward(y)
        net.step()
        if i % 500 == 0:
            print(f"step {i}: loss {losses[-1]:.4f}")

    net_train = mse(net.forward(X), y)
    net_test = mse(net.forward(Xt), yt)

    print(f"\n{'model':<12}{'train MSE':>10}{'test MSE':>10}")
    print(f"{'mean':<12}{mean_train:>10.4f}{mean_test:>10.4f}")
    print(f"{'linear':<12}{lin_train:>10.4f}{lin_test:>10.4f}")
    print(f"{'SpiralNet':<12}{net_train:>10.4f}{net_test:>10.4f}")
    print(f"noise floor (noise^2): {NOISE**2:.4f}")

    # Plot: data, true sin, linear fit, network fit
    xs = np.linspace(-np.pi, np.pi, 300).reshape(-1, 1)
    plt.figure(figsize=(8, 5))
    plt.scatter(Xt, yt, s=8, c="gray", alpha=0.6, label="test data")
    plt.plot(xs, np.sin(xs), "k--", label="true sin(x)")
    plt.plot(xs, lin(xs), "orange", label="linear fit")
    plt.plot(xs, net.forward(xs), "r", label="SpiralNet")
    plt.legend()
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.savefig("regression.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()


