import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

class SVM:
    def __init__(self, C=1.0, epochs=20, learning_rate=0.01):
        self.C = C
        self.epochs = epochs
        self.learning_rate = learning_rate

    def fit(self, X: np.ndarray, y: np.ndarray):
        N, d = X.shape
        self.w = np.zeros(d, dtype=np.float32)
        self.b = 0.0
        rng = np.random.default_rng(42)

        for epoch in range(self.epochs):
            for i in rng.permutation(N):
                x_i, a_i = X[i], y[i]
                score = x_i @ self.w + self.b

                delta_w = self.w / (N * self.C)
                delta_b = 0.0
                if a_i * score < 1:
                    delta_w -= a_i * x_i
                    delta_b = -a_i

                self.w -= self.learning_rate * delta_w
                self.b -= self.learning_rate * delta_b

    def predict(self, X: np.ndarray) -> np.ndarray:
        y = X @ self.w + self.b
        return np.where(y >= 0, 1, -1)

    def evaluate(self, X: np.ndarray, y_true: np.ndarray):
        y_predict = self.predict(X)
        return {
            "precision": precision_score(y_true, y_predict),
            "recall": recall_score(y_true, y_predict),
            "f1": f1_score(y_true, y_predict)
        }
