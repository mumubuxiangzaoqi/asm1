import numpy as np

def get_benchmarks():
    """
    Returns a list of dicts named 'benchmark'.
    """
    benchmark = []

    # benchmark(1)
    dim = 30
    b1 = {
        "funcName": "sphere",
        "description": "Sphere Model",
        "dimension": dim,
        "bounds": (-100, 100),
        "optimum": np.zeros(dim, dtype=float),
    }
    benchmark.append(b1)

    # benchmark(2)
    dim = 30
    b2 = {
        "funcName": "schwefel222",
        "description": "Schwefel's Problem 2.22",
        "dimension": dim,
        "bounds": (-10, 10),
        "optimum": np.zeros(dim, dtype=float),
    }
    benchmark.append(b2)

    # benchmark(3)
    dim = 30
    b3 = {
        "funcName": "rosenbrock",
        "description": "Rosenbrock's Function",
        "dimension": dim,
        "bounds": (-30, 30),
        "optimum": np.zeros(dim, dtype=float),
    }
    benchmark.append(b3)

    return benchmark
