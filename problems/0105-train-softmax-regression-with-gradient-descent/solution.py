import numpy as np

def train_softmaxreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for Softmax regression, optimizing parameters with Cross Entropy loss.
    """
    # Your code here
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)

    n_samples = X.shape[0]
    n_classes = int(np.max(y)) + 1

    # bias column of ones
    X_bias = np.hstack([np.ones((n_samples, 1), dtype=np.float64), X])
    n_params = X_bias.shape[1]

    # init coeff to zero
    weights = np.zeros((n_classes, n_params), dtype=np.float64)
    one_hot = np.eye(n_classes, dtype=np.float64)[y]

    losses: list[float] = []

    for _ in range(iterations):
        logits = X_bias @ weights.T

        # softmax probabilities
        shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(shifted_logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        # sum based CE loss
        clipped_probs = np.clip(probs, 1e-15, 1.0)
        loss = -float(np.sum(one_hot * np.log(clipped_probs)))
        losses.append(round(loss, 4))

        # sum based grad
        grad_logits = probs - one_hot
        grad_weights = grad_logits.T @ X_bias

        # grad desc update
        weights -= learning_rate * grad_weights

    coefficients = np.round(weights, 4).tolist()
    return coefficients, losses