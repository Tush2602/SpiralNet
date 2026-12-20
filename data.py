import numpy as np 
import matplotlib.pyplot as plt 

def make_spirals(n_per_class=300, noise=0.03, turns=2, seed = 0):
    rng = np.random.default_rng(seed=seed)
    t0 = rng.uniform(0, 1, n_per_class)
    t1 = rng.uniform(0, 1, n_per_class)

    r0 = 0.05 + 0.95 * t0
    r1 = 0.05 + 0.95 * t1

    theta0 = t0 * turns * 2 * np.pi
    theta1 = t1 * turns * 2 * np.pi + np.pi

    x0 = r0 * np.cos(theta0) + rng.normal(loc= 0, scale = noise, size= n_per_class)
    x1 = r1 * np.cos(theta1) + rng.normal(loc= 0, scale = noise, size= n_per_class)
    y0 = r0 * np.sin(theta0) + rng.normal(loc= 0, scale = noise, size= n_per_class)
    y1 = r1 * np.sin(theta1) + rng.normal(loc= 0, scale = noise, size= n_per_class)

    X0 = np.column_stack([x0, y0])
    X1 = np.column_stack([x1, y1])
    X = np.vstack([X0, X1])
    y= np.vstack([np.zeros((n_per_class, 1)), np.ones((n_per_class, 1))])

    return X, y

def make_sine(n= 300, noise = 0.2, seed = 0):
    rng = np.random.default_rng(seed=seed)
    x = rng.uniform(-np.pi, np.pi, (n,1))
    y = np.sin(x) + rng.normal(0, noise, (n,1))
    return x,y


if __name__ == "__main__":
    X_train , y_train = make_spirals(seed = 0)
    X_test, y_test = make_spirals(seed = 1)

    print(X_train.shape, y_train.shape, y_train.dtype)
    print(y_train.mean())
    print(np.allclose(X_train, X_test))

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (X, y), title in zip(axes, [(X_train, y_train), (X_test, y_test)], ["train (seed 0)", "test (seed 1)"]):
        ax.scatter(X[y[:, 0] == 0, 0], X[y[:, 0] == 0, 1], s = 5, c= "red", label = "class 0")
        ax.scatter(X[y[:, 0] == 1, 0], X[y[:, 0] == 1, 1], s = 5, c= "blue", label = "class 1")

        ax.set_title(title)
        ax.axis("equal")
        ax.legend()

    plt.show()






    