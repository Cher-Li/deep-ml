import numpy as np

def gaussian_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Implements Gaussian Naive Bayes classifier.
    
    Args:
        X_train: Training features (shape: N_train x D)
        y_train: Training labels (shape: N_train)
        X_test: Test features (shape: N_test x D)
    
    Returns:
        Predicted class labels for X_test (shape: N_test)
    """
    # Your code here
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test, dtype=np.float64)

    classes = np.unique(y_train)
    n_classes = len(classes)
    n_features = X_train.shape[1]
    n_test = X_test.shape[0]

    # log prior probabilities: log(N_c / N_train)
    log_priors = np.zeros(n_classes, dtype=np.float64)

    # mean and variance per class and feature
    means = np.zeros((n_classes, n_features), dtype=np.float64)
    variances = np.zeros((n_classes, n_features), dtype=np.float64)

    epsilon = 1e-9
    n_train = X_train.shape[0]

    for idx, c in enumerate(classes):
        X_c = X_train[y_train == c]
        log_priors[idx] = np.log(X_c.shape[0] / n_train)
        means[idx] = np.mean(X_c, axis=0)
        variances[idx] = np.var(X_c, axis=0) + epsilon

    # log posterior for each test sample
    # For feature j and class c:
    # log p(x_j | c) = -0.5 * log(2 * pi * var_{c,j}) - ((x_j - mean_{c,j})^2) / (2 * var_{c,j})
    log_posteriors = np.zeros((n_test, n_classes), dtype=np.float64)

    for idx in range(n_classes):
        mean_c = means[idx]
        var_c = variances[idx]

        log_norm_const = -0.5 * np.sum(np.log(2.0 * np.pi * var_c))
        log_likelihood = log_norm_const - 0.5 * np.sum(
            ((X_test - mean_c) ** 2) / var_c, axis=1
        )
        log_posteriors[:, idx] = log_priors[idx] + log_likelihood

    best_class_indices = np.argmax(log_posteriors, axis=1)
    return classes[best_class_indices]