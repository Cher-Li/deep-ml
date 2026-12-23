import numpy as np

def k_nearest_neighbors(points, query_point, k):
    """
    Find k nearest neighbors to a query point
    
    Args:
        points: List of tuples representing points [(x1, y1), (x2, y2), ...]
        query_point: Tuple representing query point (x, y)
        k: Number of nearest neighbors to return
    
    Returns:
        List of k nearest neighbor points as tuples
        When distances are tied, points appearing earlier in the input list come first.
    """
    # *
    pts_arr = np.asarray(points, dtype = float)
    q_arr = np.asarray(query_point, dtype = float)

    # 1. distance from query_point to each point in list
    distances = np.linalg.norm(pts_arr - q_arr, axis = 1)

    # maintain orig order when tie
    sorted_indices = np.argsort(distances, kind = "mergesort")[:k]

    # k points w/ smallest distance
    return [tuple(points[i]) for i in sorted_indices]