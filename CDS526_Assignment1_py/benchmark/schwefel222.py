# benchmark/schwefel222.py
import numpy as np

def schwefel222(x):
    d = 30
    if len(x) != d:
        raise ValueError(
            "Error. \nInput must be of dimension %d. The dimension of current input is %d."
            % (d, len(x))
        )
    x = np.asarray(x, dtype=float)

    if np.min(x) < -10:
        raise ValueError("Error. \n At least one element exceeds the lower bound.")
    if np.max(x) > 10:
        raise ValueError("Error. \n At least one element exceeds the upper bound.")

    absx = np.abs(x)
    return float(np.sum(absx) + np.prod(absx))
