import numpy as np 

class SpiralNet:
    def __init__(self, input_dim = 2, hidden = 32, task = "classification", seed = 0, lr : float = 0.001, init = "he"):
        self.input_dim = input_dim
        self.hidden = hidden
        self.task = task
        self.seed = seed
        self.lr = lr
        self.init = init

        self.rng = np.random.default_rng(seed=self.seed)

        #weight 
        self.W1 = self._weight_init(self.input_dim, self.hidden)
        self.W2 = self._weight_init(self.hidden, self.hidden)
        self.W3 = self._weight_init(self.hidden, 1)

        #bias
        self.b1 = np.zeros((1, self.hidden))
        self.b2 = np.zeros((1, self.hidden))
        self.b3 = np.zeros((1, 1))

        self.cache = {}
        self.grads = {}

    def forward(self, X): 
        """Function used for the the purpose of serving the output."""
        #forward propogation 
        Z1 = X @ self.W1 + self.b1
        A1 = self._relu(Z1)
        Z2 = A1 @ self.W2 + self.b2
        A2 = self._relu(Z2)
        Z3 = A2 @ self.W3 + self.b3
        A3 = Z3
        if self.task =="classification":
            A3 = self._sigmoid(Z3)

        self.cache = {"Z1" : Z1, "A1" : A1, "Z2" : Z2, "A2" : A2, "Z3" : Z3, "A3" : A3, "X" : X}

        return A3

    def loss(self, y, y_pred):
        """Function used for the purpose of calculation of loss."""
        assert y.shape == y_pred.shape
        if self.task == "classification":
            y_pred = np.clip(y_pred, 1e-12, 1- 1e-12)
            return - np.mean(y * np.log(y_pred) + (1-y) * np.log(1- y_pred))
        if self.task == "regression":
            return 0.5 * np.mean((y - y_pred)**2)

    def backward(self, y):
        N = y.shape[0]
        P = self.cache["A3"]
        A2 = self.cache["A2"]

        dZ3 = (P-y)/N   # (N , 1)
        dW3 = A2.T @ dZ3  #(H,1)
        db3 = np.sum(dZ3, axis=0, keepdims=True)  # (1, 1)

        W3 = self.W3
        Z2 = self.cache["Z2"]
        A1 = self.cache["A1"]

        dA2 = dZ3 @ W3.T 
        dZ2 = dA2 * (Z2 > 0)
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        W2 = self.W2
        Z1 = self.cache["Z1"]
        X = self.cache["X"]

        dA1 = dZ2 @ W2.T
        dZ1 = dA1 * (Z1 > 0)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis = 0, keepdims=True)

        self.grads = {
                "W1" : dW1,
                "b1" : db1,
                "W2" : dW2,
                "b2" : db2,
                "W3" : dW3,
                "b3" : db3
            }

    def step(self):
        self.W1 -= self.lr * self.grads["W1"]
        self.W2 -= self.lr * self.grads["W2"]
        self.W3 -= self.lr * self.grads["W3"]
        self.b1 -= self.lr * self.grads["b1"]
        self.b2 -= self.lr * self.grads["b2"]
        self.b3 -= self.lr * self.grads["b3"]

    def _sigmoid(self, Z):
        return np.where(Z>0, 1/(1+ np.exp(-Z)), np.exp(Z)/(1 + np.exp(Z)))

    def _relu(self, Z):
        return np.maximum(0, Z)

    def _weight_init(self, n_in:int, n_out :int):
        if self.init == "zeros":
            return np.zeros((n_in, n_out))
        if self.init == "normal":
            scale = 1.0
        elif self.init == "he":
            scale = np.sqrt(2/n_in)
        else:
            raise ValueError(f"unknown init: {self.init}")
        return self.rng.normal(loc=0, scale=scale, size = (n_in, n_out))

    def metrics(self, y, y_preds):
        p = (y_preds >= 0.5).astype(int)
        accuracy = np.mean(p == y)
        return accuracy

