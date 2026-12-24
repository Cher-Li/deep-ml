import numpy as np

class NaiveBayes():
    def __init__(self, smoothing=1.0):
        # Initialize smoothing
        self.smoothing = float(smoothing)
        self.single_class_ = None
        self.log_priors_ = None
        self.log_prob_1_ = None
        self.log_prob_0_ = None

    def forward(self, X, y):
        # Fit model to binary features X and labels y
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        classes = np.unique(y)
        if classes.size == 1:
            self.single_class_ = int(classes[0])
            self.log_priors_ = None
            self.log_prob_1_ = None
            self.log_prob_0_ = None
            return self

        self.single_class_ = None
        n_samples = X.shape[0]
        n_classes = 2  # Binary classes: 0 and 1

        self.log_priors_ = np.full(n_classes, -np.inf, dtype=np.float64)
        self.log_prob_1_ = np.zeros((n_classes, X.shape[1]), dtype=np.float64)
        self.log_prob_0_ = np.zeros((n_classes, X.shape[1]), dtype=np.float64)

        for c in (0, 1):
            mask = y == c
            n_c = np.sum(mask)
            if n_c == 0:
                continue

            self.log_priors_[c] = np.log(n_c) - np.log(n_samples)

            # each binary feature 2 possible states (0 or 1), denom adds 2 * smoothing
            feature_ones = np.sum(X[mask] == 1, axis=0, dtype=np.float64)
            denom = n_c + 2.0 * self.smoothing

            p1 = (feature_ones + self.smoothing) / denom
            p0 = (n_c - feature_ones + self.smoothing) / denom

            with np.errstate(divide="ignore"):
                self.log_prob_1_[c] = np.log(p1)
                self.log_prob_0_[c] = np.log(p0)

        return self

    def predict(self, X):
        # Predict class labels for test set X
        X = np.asarray(X)

        n_test = X.shape[0]
        if self.single_class_ is not None:
            return np.full(n_test, self.single_class_, dtype=int)

        if self.log_priors_ is None:
            raise RuntimeError("Model must be fitted with forward(X, y) before calling predict(X).")

        # (n_classes, n_test)
        scores = np.empty((2, n_test), dtype=np.float64)
        is_one = X == 1

        for c in (0, 1):
            # log P(x_j = 1 | y = c) where X == 1 and log P(x_j = 0 | y = c) elsewhere
            log_likelihood = np.where(
                is_one, self.log_prob_1_[c], self.log_prob_0_[c]
            ).sum(axis=1)
            scores[c] = self.log_priors_[c] + log_likelihood

        return np.argmax(scores, axis=0).astype(int)