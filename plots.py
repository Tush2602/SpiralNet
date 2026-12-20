import numpy as np
import matplotlib.pyplot as plt


def plot_boundary_net(net, X, y, ax=None, title=""):
    """Color the plane by the network's prediction and scatter the data on top."""
    if ax is None:
        ax = plt.gca()

    # 1. A fine 200x200 grid covering the data region.
    xs = np.linspace(-1.2, 1.2, 200)
    xx, yy = np.meshgrid(xs, xs)                 # both (200, 200)

    # 2. Flatten into a list of (x, y) points: (40000, 2).
    #    Two columns because the network's input dimension is 2.
    grid = np.c_[xx.ravel(), yy.ravel()]

    # 3. Predict at every grid point, then reshape back to the grid layout.
    #    ravel and reshape use the same element order, so values land in the right cells.
    P = net.forward(grid).reshape(xx.shape)

    # 4. Fill two regions: P < 0.5 (class 0) and P > 0.5 (class 1).
    ax.contourf(xx, yy, P, levels=[0, 0.5, 1], colors=["#ffb3b3", "#b3b3ff"], alpha=0.5)

    # 5. Data points on top, split by label with the 1D mask from Day 1.
    m0 = y[:, 0] == 0
    m1 = y[:, 0] == 1
    ax.scatter(X[m0, 0], X[m0, 1], s=6, c="red", label="class 0")
    ax.scatter(X[m1, 0], X[m1, 1], s=6, c="blue", label="class 1")

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.set_title(title)


def plot_loss_curves(loss_net, loss_log, save_path=None):
    """Loss of SpiralNet vs the logistic-regression baseline, on a log scale."""
    plt.figure(figsize=(8, 5))
    plt.plot(loss_net, label="SpiralNet")


