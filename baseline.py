import numpy as np 

class LogisticRegression:
    def __init__(self, iteration, learning_rate):
        self.iteration = iteration
        self.learning_rate = learning_rate
        self.cost = []
        self.tol = 1e-5

    def fit(self, X, y):
        self.X = X
        self.y = y

        self.m, self.n = self.X.shape

        self.W = np.zeros((self.n, 1), dtype=float)   # (n, 1)  --> Shape of W 
        self.b = 0

        for i in range(self.iteration):
            self._update_weight()
            self.cost.append(self._cost_function())

    def _sigmoid(self, Z):
        return np.where(Z>0 , 1/(1+np.exp(-Z)), np.exp(Z)/(1+ np.exp(Z)))

    def _update_weight(self):
        self.y_pred = self.predict(self.X)

        assert self.y_pred.shape == self.y.shape
        
        dW = self.X.T.dot(self.y_pred - self.y)/self.m
        db = np.mean(self.y_pred - self.y)

        self.W -= self.learning_rate * dW
        self.b -= self.learning_rate * db


    def predict(self, X):
        Z = X @ self.W + self.b
        return self._sigmoid(Z)
    
    def _cost_function(self):
        p = np.clip(self.y_pred, 1e-12, 1-(1e-12))
        return -np.mean(self.y * np.log(p) + (1- self.y) * np.log(1 - p))

    def metrics(self, y, y_pred):
        prediction = (y_pred >= 0.5).astype(int)
        accuracy = np.mean(prediction == y)
        return accuracy

import matplotlib.pyplot as plt

def plot_boundary(model, X, y, title="Logistic regression boundary"):
    w0 = model.W[0, 0]
    w1 = model.W[1, 0]
    b = model.b

    mask0 = y[:, 0] == 0   # class 0 
    mask1 = y[:, 0] == 1   # class 1 
    plt.scatter(X[mask0, 0], X[mask0, 1], s=5, c="red", label="class 0")   # This plot class 0 in red color ...... X[mask0, 0] --> First feature for class 0, X[mask0, 1] ---> Second feature for class 0
    plt.scatter(X[mask1, 0], X[mask1, 1], s=5, c="blue", label="class 1")  # This plot class 1 in blue color 

    xs = np.linspace(-1.2, 1.2, 100)
    ys = -(w0 * xs + b) / w1
    plt.plot(xs, ys, color="black", linewidth=2, label="decision boundary")

    plt.xlim(-1.2, 1.2)
    plt.ylim(-1.2, 1.2)
    plt.gca().set_aspect("equal")
    plt.title(title)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    from data import make_spirals
    X_train, y_train = make_spirals(seed=0)
    X_test, y_test = make_spirals(seed=1)

    model = LogisticRegression(iteration=2000, learning_rate=0.5)
    model.fit(X_train, y_train)
    print(model.cost[0], model.cost[-1])
    print(f"weight of the model is {model.W}")
    print(f"Accuracy of the model on training data is {model.metrics(y_train, model.predict(X_train))}")
    print(f"Accuracy of the model on testing data is {model.metrics(y_test, model.predict(X_test))}")
    weight = model.W
    bias = model.b

    plot_boundary(model, X_train, y_train)