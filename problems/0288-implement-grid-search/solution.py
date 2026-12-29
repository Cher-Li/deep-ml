import numpy as np
from itertools import product

def grid_search(X_train: np.ndarray, y_train: np.ndarray, 
                X_val: np.ndarray, y_val: np.ndarray,
                param_grid: dict, model_fn: callable, 
                scoring_fn: callable) -> tuple:
    # getting param names and corresponding value lists
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())

    best_score = float('-inf')
    best_params = None

    # all combinations of parameter values
    for values in product(*param_values):
        params = dict(zip(param_names, values))
        y_pred = model_fn(X_train, y_train, X_val, **params)
        score = scoring_fn(y_val, y_pred)

        # update best_score
        if score > best_score:
            best_score = score
            best_params = params

    return best_params, round(best_score, 4)