import numpy as np

def stratified_kfold_indices(y, n_splits):
    """
    Generate train/test indices for stratified K-fold cross-validation.

    Args:
        y: 1D array-like of integer class labels
        n_splits: number of folds

    Returns:
        A list of [train_indices, test_indices] pairs, one per fold.
    """
    y_arr = np.asarray(y)
    n_samples = len(y_arr)

    classes, counts = np.unique(y_arr, return_counts=True)
    min_class_size = int(counts.min())
    if n_splits > min_class_size:
        raise ValueError(
            f"n_splits ({n_splits}) must be <= size of smallest class ({min_class_size})."
        )

    # partition each class indices into n_splits groups
    per_class_groups = {}
    for cls in classes:
        cls_indices = [int(i) for i in np.flatnonzero(y_arr == cls)]
        m = len(cls_indices)
        base, rem = divmod(m, n_splits)
        groups = []
        offset = 0
        for fold_idx in range(n_splits):
            size = base + (1 if fold_idx < rem else 0)
            groups.append(cls_indices[offset : offset + size])
            offset += size
        per_class_groups[cls] = groups

    all_indices = list(range(n_samples))
    splits = []
    for fold_idx in range(n_splits):
        test_set = set()
        for cls in classes:
            test_set.update(per_class_groups[cls][fold_idx])

        test_indices = sorted(test_set)
        train_indices = [idx for idx in all_indices if idx not in test_set]
        splits.append([train_indices, test_indices])

    return splits