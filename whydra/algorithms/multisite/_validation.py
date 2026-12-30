"""Validation for multisite datasets with different observed variables."""

from numbers import Integral

import numpy as np

from ..graph_core.validation import validate_node_names


def validate_multisite(datasets, variables, node_names=None):
    """Return validated float arrays, global variable indices, and node names.

    Global indices must cover ``0..p-1`` across the views. Every view is
    nonempty and contains each index at most once.
    """
    if len(datasets) != len(variables):
        msg = "datasets and variables must have the same length"
        raise ValueError(msg)
    if not datasets:
        msg = "at least one dataset is required"
        raise ValueError(msg)

    arrays = []
    views = []
    for data, view in zip(datasets, variables, strict=True):
        array = np.asarray(data, dtype=float)
        if array.ndim != 2 or array.shape[0] < 2:
            msg = "each dataset must be a 2D array with at least two rows"
            raise ValueError(msg)
        if not np.isfinite(array).all():
            msg = "datasets must contain only finite values"
            raise ValueError(msg)
        indices = list(view)
        if not indices:
            msg = "each variable view must be nonempty"
            raise ValueError(msg)
        if any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral)
            for v in indices
        ):
            msg = "variable indices must be integers"
            raise ValueError(msg)
        indices = [int(v) for v in indices]
        if any(v < 0 for v in indices):
            msg = "variable indices must be nonnegative"
            raise ValueError(msg)
        if len(set(indices)) != len(indices):
            msg = "variable indices within a view must be unique"
            raise ValueError(msg)
        if array.shape[1] != len(indices):
            msg = "dataset columns must match the variable view length"
            raise ValueError(msg)
        if np.any(np.ptp(array, axis=0) == 0):
            msg = "datasets must not contain zero variance columns"
            raise ValueError(msg)
        arrays.append(array)
        views.append(indices)

    observed = set().union(*(set(view) for view in views))
    inferred_p = max(observed) + 1
    if node_names is None:
        names = [f"X{i + 1}" for i in range(inferred_p)]
    else:
        names = validate_node_names(node_names, len(node_names))
    p = len(names)
    if observed != set(range(p)):
        msg = "variables must cover all columns with indices from 0 to p - 1"
        raise ValueError(msg)
    return arrays, views, names
