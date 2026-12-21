
import numpy as np

def gini_impurity(y):
    """
    Calculate Gini Impurity for a list of class labels.

    :param y: List of class labels
    :return: Gini Impurity rounded to three decimal places
    """
    arr = np.asarray(y)
    if arr.size == 0:
        return 0.0

    _, counts = np.unique(arr, return_counts = True)
    probs = counts / arr.size # * 
    val = 1.0 - np.sum(np.square(probs))

    return round(val,3)