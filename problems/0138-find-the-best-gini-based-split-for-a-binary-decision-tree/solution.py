import numpy as np
from typing import Tuple

def _gini(y: np.ndarray) -> float:
    # n = y.size
    # if n == 0:
    #     return 0.0
    # p1 = np.count_nonzero(y == 1) / n
    # p0 = 1.0 - p1
    # return 1.0 - (p0 * p0 + p1 * p1)
    
    if y.size == 0:
            return 0.0
    p = y.mean()
    return 1.0 - (p**2 + (1 - p)**2)
    

def find_best_split(X: np.ndarray, y: np.ndarray) -> Tuple[int, float]:
    """Return the (feature_index, threshold) that minimises weighted Gini impurity."""
    # ✏️ TODO: implement
    X = np.asarray(X)
    y = np.asarray(y)
    n_samples, n_features = X.shape

    best_gini = float("inf")
    best_feature: int = -1
    best_threshold: float = float("nan")
    # tol = 1e-12

    for f in range(n_features):
        for threshold in np.unique(X[:, f]):
            left = y[X[:, f] <= threshold]
            right = y[X[:, f] > threshold]
            g_left, g_right = _gini(left), _gini(right)
            weighted = (len(left) * g_left + len(right) * g_right) / n_samples
            if weighted < best_gini:
                best_gini, best_feature, best_threshold = weighted, f, threshold

    return best_feature, float(best_threshold)

    # for feature_idx in range(n_features):
    #     col = X[:, feature_idx]
    #     unique_vals = np.unique(col)
    #     if unique_vals.size < 2:
    #         continue

    #     thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0

    #     for threshold in thresholds:
    #         left_mask = col <= threshold
    #         right_mask = ~left_mask

    #         n_left = int(np.count_nonzero(left_mask))
    #         n_right = n_samples - n_left
    #         if n_left == 0 or n_right == 0:
    #             continue

    #         g_left = _gini(y[left_mask])
    #         g_right = _gini(y[right_mask])
    #         weighted_gini = (n_left / n_samples) * g_left + (n_right / n_samples) * g_right # want to minimize

    #         # if weighted_gini < best_gini - tol:
    #         if weighted_gini < best_gini:
    #             best_gini = weighted_gini
    #             best_feature = feature_idx
    #             best_threshold = float(threshold)

    # if best_feature == -1:
    #     raise ValueError("No valid split found across any feature.")

    # return best_feature, float(best_threshold)