# utils/cauchy.py
import numpy as np

def cauchy(N=None, M=None):
    if N is None and M is None:
        return np.random.randn() / np.random.randn()

    if N is not None and M is None:
        N = int(N)
        return np.random.randn(N, N) / np.random.randn(N, N)

    N = int(N)
    M = int(M)
    return np.random.randn(N, M) / np.random.randn(N, M)
