# utils/boundData.py
import numpy as np

def boundData(data, lb, ub):
    x = np.asarray(data, dtype=float)
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)

    # clip to [lb, ub]
    return np.minimum(np.maximum(x, lb), ub)
