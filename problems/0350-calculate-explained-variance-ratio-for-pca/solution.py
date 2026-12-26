import numpy as np

def explained_variance_ratio(X):
    """
    Calculate the explained variance ratio for PCA.

    Args:
        X: Data matrix of shape (n_samples, n_features)

    Returns:
        List of explained variance ratios sorted in descending order
    """
    X = np.array(X, dtype=float)
    X_centered = X - np.mean(X, axis=0)

    # covariance matrix
    cov_matrix = np.cov(X_centered, rowvar=False, bias=False)

    eigenvalues, _ = np.linalg.eigh(cov_matrix)

    # descending order
    eigenvalues = np.sort(eigenvalues)[::-1]

    explained_variance = eigenvalues / np.sum(eigenvalues)

    return explained_variance.tolist()