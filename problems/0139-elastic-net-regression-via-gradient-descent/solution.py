import numpy as np

def elastic_net_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha1: float = 0.1,
    alpha2: float = 0.1,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-4,
) -> tuple:
    # Implement Elastic Net regression here
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=float)
    b = 0.0

    # make prediction
    for i in range(max_iter):
        y_hat = X @ w + b
        error = y_hat - y

        grad_w = (X.T @ error) / n_samples + alpha1 * np.sign(w) + 2.0 * alpha2 * w # uses the 2.0 here
        grad_b = float(np.mean(error))

        w_new = w - learning_rate * grad_w
        b_new = b - learning_rate * grad_b

        # check for convergence
        # if np.max(np.abs(w_new - w)) < tol and abs(b_new - b) < tol:
        if float(np.sum(np.abs(grad_w))) < tol:
            w, b = w_new, b_new
            break

        w, b = w_new, b_new
    
    return w, float(b)