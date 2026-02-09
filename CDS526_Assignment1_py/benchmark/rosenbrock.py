# benchmark/rosenbrock.py
import numpy as np

def rosenbrock(x):
    d = 30
    if len(x) != d:
        raise ValueError(
            "Error. \nInput must be of dimension %d. The dimension of current input is %d."
            % (d, len(x))
        )
    x = np.asarray(x, dtype=float)

    if np.min(x) < -30:
        raise ValueError("Error. \n At least one element exceeds the lower bound.")
    if np.max(x) > 30:
        raise ValueError("Error. \n At least one element exceeds the upper bound.")

    y = 0.0
    for i in range(len(x) - 1):
        y += 100.0 * (x[i + 1] - x[i] ** 2) ** 2 + (x[i] - 1.0) ** 2
    return float(y)
