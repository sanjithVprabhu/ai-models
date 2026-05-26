"""Rosenblatt's perceptron (1958). Linear binary classifier, online learning rule:
   w <- w + lr * (y - y_hat) * x.  Converges iff data is linearly separable."""
import numpy as np


class Perceptron:
    def __init__(self, n_features: int, lr: float = 0.1):
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.lr = lr

    def predict(self, X):
        return (X @ self.w + self.b >= 0).astype(np.int32)

    def fit(self, X, y, epochs: int = 20):
        for ep in range(epochs):
            errors = 0
            for xi, yi in zip(X, y):
                yhat = int(xi @ self.w + self.b >= 0)
                upd = self.lr * (yi - yhat)
                self.w += upd * xi
                self.b += upd
                errors += int(upd != 0)
            if errors == 0:
                break
        return self


def main():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int32)  # linearly separable
    p = Perceptron(n_features=2).fit(X, y, epochs=50)
    acc = (p.predict(X) == y).mean()
    print(f"perceptron train acc = {acc:.3f}   w={p.w}  b={p.b:.3f}")


if __name__ == "__main__":
    main()
