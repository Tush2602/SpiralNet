import numpy as np
from model import SpiralNet
from data import make_spirals


def accuracy(P, y):
    return np.mean((P >= 0.5).astype(float) == y)


def run(lr=0.5, hidden=32, init="he", steps=5000, seed=0):
    X, y = make_spirals(seed=0)
    X_test, y_test = make_spirals(seed=1)
    net = SpiralNet(hidden=hidden, seed=seed, lr=lr, init=init)

    losses = []
    with np.errstate(all="ignore"):
        for i in range(steps):
            P = net.forward(X)
            L = net.loss(y, P)
            losses.append(L)
            if np.isnan(L):          
                break
            net.backward(y)
            net.step()

        final_loss = net.loss(y, net.forward(X))
        test_acc = accuracy(net.forward(X_test), y_test)

    losses = np.array(losses)
    nan_step = int(np.argmax(np.isnan(losses))) if np.isnan(losses).any() else None
    return {
        "final_loss": final_loss,
        "test_acc": test_acc,
        "max_loss": np.nanmax(losses),    # a big max means a spike somewhere
        "nan_step": nan_step,
        "losses": losses,
    }


def show(name, setting, r):
    print(f"{name:<8}{str(setting):<8}"
          f"loss={r['final_loss']:.4f}  test_acc={r['test_acc']:.3f}  "
          f"max_loss={r['max_loss']:.2f}  nan_at={r['nan_step']}")


if __name__ == "__main__":
    for lr in (0.05, 0.5, 2.0):
        show("lr", lr, run(lr=lr))

    for h in (4, 8, 32):
        show("hidden", h, run(hidden=h))

    for init in ("zeros", "normal", "he"):
        show("init", init, run(init=init))