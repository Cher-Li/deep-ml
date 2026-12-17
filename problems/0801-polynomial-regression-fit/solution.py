import numpy as np

def fit_polynomial(x, y, degree):
    """
    Fit a polynomial of the given degree to (x, y) by least squares.

    Args:
        x: list/array of input values, length n
        y: list/array of target values, length n
        degree: non-negative integer, the polynomial degree

    Returns:
        List of coefficients [c_0, c_1, ..., c_degree] in increasing power order.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    degree = int(degree)
    n = x_arr.shape[0]

    # * vandermonde matrix, columns [1, x, x^2, ..., x^degree]
    X = np.vander(x_arr, N = degree + 1, increasing = True)

    # coeffs, _, _, _ = np.linalg.lstsq(X, y_arr, rcond=None)
    # return coeffs.tolist()
    XTX = X.T @ X
    XTy = X.T @ y
    coeffs = np.linalg.inv(XTX) @ XTy

    return coeffs.tolist()