import numpy as np

def pca_reconstruction_error(X: np.ndarray, n_components: int) -> float:
    """
    Compute the mean squared reconstruction error from PCA.

    Args:
        X: Data matrix of shape (n_samples, n_features)
        n_components: Number of principal components to keep

    Returns:
        The mean squared reconstruction error (float)
    """
    # centering
    mean = np.mean(X, axis=0)
    X_centered = X - mean

    # population covar matrix 
    n_samples = X.shape[0]
    cov = (X_centered.T @ X_centered) / n_samples

    # eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    # top principal components
    idx = np.argsort(eigenvalues)[::-1]
    principal_components = eigenvectors[:, idx[:n_components]]

    # project data onto principal components
    X_projected = X_centered @ principal_components

    # reconstruct data
    X_reconstructed = X_projected @ principal_components.T + mean

    mse = np.mean((X - X_reconstructed) ** 2)

    return float(mse)