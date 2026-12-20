import numpy as np 
import matplotlib.pyplot as plt
from model import SpiralNet
from data import make_spirals
from baseline import LogisticRegression
from plots import plot_boundary_net, plot_loss_curves

LEARNING_RATE = 0.5
ITERATION = 5000

def main():
    X, y = make_spirals(seed=0)
    X_test, y_test = make_spirals(seed=1)

    baseline = LogisticRegression(iteration=ITERATION, learning_rate=LEARNING_RATE)
    baseline.fit(X, y)
    loss_log = baseline.cost
    score_base_train = baseline.metrics(y, baseline.predict(X))
    score_base_test = baseline.metrics(y_test, baseline.predict(X_test))

    net = SpiralNet(lr=LEARNING_RATE)
    loss_net = []

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    snap = {0: axes[0], 1000: axes[1], 5000: axes[2]}

    for i in range(ITERATION + 1):
        P = net.forward(X)
        L = net.loss(y, P)
        net.backward(y)
        loss_net.append(L)
        net.step()
        if i in snap:                                   # INSIDE the loop
            plot_boundary_net(net, X, y, ax=snap[i], title=f"step {i}")
        if i % 500 == 0:
            print(f"step {i}: loss {L:.4f}")

    score_net_train = net.metrics(y, net.forward(X))
    score_net_test = net.metrics(y_test, net.forward(X_test))
    print("Baseline  train/test:", score_base_train, score_base_test)
    print("SpiralNet train/test:", score_net_train, score_net_test)

    fig.tight_layout()
    fig.savefig("boundaries.png", dpi=150)
    plot_loss_curves(loss_net, loss_log, save_path="loss.png")
    plt.show()

if __name__=="__main__":
    main()




