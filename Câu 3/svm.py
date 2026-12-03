import numpy as np
class SVM:

    def __init__(
        self,
        C: float = 1.0,
        epochs: int = 20,
        learning_rate: float = 0.05,
        random_state: int = 42,
        feature_scale: float = 1.0,
    ):
        self.C = C
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.feature_scale = feature_scale

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        n_positive = np.count_nonzero(y == 1)
        weight_positive = n_samples / (2 * n_positive)
        weight_negative = n_samples / (2 * (n_samples - n_positive))
        sample_weights = np.where(y == 1, weight_positive, weight_negative)

        self.mean_ = X.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.w = np.zeros(n_features, dtype=np.float32)
        self.b = 0.0
        rng = np.random.default_rng(self.random_state)
        x_i = np.empty_like(self.w)
        delta_w_hinge = np.empty_like(self.w)

        total_penalty = n_samples * self.C
        hinge_weight = total_penalty / (1 + total_penalty)
        regularization = 1 / (1 + total_penalty)

        for epoch in range(self.epochs):
            step = self.learning_rate / np.sqrt(epoch + 1)
            shrink = 1 - step * regularization
            hinge_step = step * hinge_weight

            for i in rng.permutation(n_samples):
                np.subtract(X[i], self.mean_, out=x_i, dtype=np.float32)
                x_i *= self.feature_scale
                a_i = y[i]
                score = float(self.w @ x_i) + self.b
                margin = a_i * score

                self.w *= shrink
                if margin < 1:
                    update = hinge_step * a_i * sample_weights[i]
                    np.multiply(x_i, update, out=delta_w_hinge)
                    self.w += delta_w_hinge
                    self.b += update

        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Tính wᵀ(x - mean) sau chuẩn hóa, rồi cộng bias."""
        scores = np.empty(len(X), dtype=np.float64)
        scaled_w = self.w * self.feature_scale
        offset = float(self.mean_ @ scaled_w)
        for start in range(0, len(X), 32):
            batch = slice(start, start + 32)
            scores[batch] = (X[batch] @ scaled_w).astype(np.float64) - offset + self.b
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(X) >= 0, 1, -1)

    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
        predicted_positive = self.predict(X) == 1
        actual_positive = y_true == 1
        tp = int(np.count_nonzero(predicted_positive & actual_positive))
        fp = int(np.count_nonzero(predicted_positive & ~actual_positive))
        fn = int(np.count_nonzero(~predicted_positive & actual_positive))
        return {
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        }
