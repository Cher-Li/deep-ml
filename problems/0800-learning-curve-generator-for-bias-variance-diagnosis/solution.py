import numpy as np

def _poly_features(X, degree):
    # Vandermonde design matrix for X of shape (m, 1) 
    x = np.asarray(X, dtype=float).reshape(-1)
    return np.vander(x, N=degree + 1, increasing=True)

def learning_curve(X_train, y_train, X_val, y_val, train_sizes, degree, bias_threshold=0.5, variance_threshold=0.5):
    """
    Generate a learning curve and diagnose bias vs variance.

    Returns a dict with 'train_errors', 'val_errors', and 'diagnosis'.
    """
    # * 

    y_train_arr = np.asarray(y_train, dtype=float).reshape(-1)
    y_val_arr = np.asarray(y_val, dtype=float).reshape(-1)

    Phi_val = _poly_features(X_val, degree)

    train_errors = []
    val_errors = []

    for n in train_sizes:
        n_int = int(n)
        Phi_sub = _poly_features(X_train[:n_int], degree)
        y_sub = y_train_arr[:n_int]

        # least squares weights, moore-penrose pseudoinverse
        w = np.linalg.pinv(Phi_sub) @ y_sub

        train_pred = Phi_sub @ w
        val_pred = Phi_val @ w

        train_mse = float(np.mean((train_pred - y_sub) ** 2))
        val_mse = float(np.mean((val_pred - y_val_arr) ** 2))

        train_errors.append(train_mse)
        val_errors.append(val_mse)

    final_train = train_errors[-1]
    final_val = val_errors[-1]

    # diagnosis section
    if final_train > bias_threshold:
        diagnosis = "high_bias"
    elif (final_val - final_train) > variance_threshold:
        diagnosis = "high_variance"
    else:
        diagnosis = "good_fit"

    return {
        "train_errors": train_errors,
        "val_errors": val_errors,
        "diagnosis": diagnosis,
    }