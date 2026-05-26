"""Two-layer MLP, full forward + backward by hand in NumPy.
   Trains on the canonical XOR dataset, which a single perceptron cannot solve."""
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_grad(s):  # s is sigmoid(x)
    return s * (1.0 - s)


class MLP:
    def __init__(self, n_in, n_hidden, n_out, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(scale=0.5, size=(n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(scale=0.5, size=(n_hidden, n_out))
        self.b2 = np.zeros(n_out)

    def forward(self, X):
        self.X = X
        self.z1 = X @ self.W1 + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2

    def backward(self, y, lr=0.5):
        # binary cross-entropy + sigmoid -> dL/dz2 = a2 - y
        dz2 = (self.a2 - y) / y.shape[0]
        dW2 = self.a1.T @ dz2
        db2 = dz2.sum(0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * sigmoid_grad(self.a1)
        dW1 = self.X.T @ dz1
        db1 = dz1.sum(0)
        for p, g in [(self.W1, dW1), (self.b1, db1), (self.W2, dW2), (self.b2, db2)]:
            p -= lr * g

    def loss(self, y):
        eps = 1e-9
        return -np.mean(y * np.log(self.a2 + eps) + (1 - y) * np.log(1 - self.a2 + eps))


def main():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    y = np.array([[0], [1], [1], [0]], dtype=np.float32)  # XOR
    mlp = MLP(2, 8, 1)
    for ep in range(5000):
        mlp.forward(X)
        mlp.backward(y, lr=0.5)
        if ep % 1000 == 0:
            print(f"epoch {ep}  loss={mlp.loss(y):.4f}")
    preds = (mlp.forward(X) > 0.5).astype(int)
    print("XOR predictions:", preds.flatten().tolist())


if __name__ == "__main__":
    main()
