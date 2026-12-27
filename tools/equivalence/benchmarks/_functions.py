"""Benchmark functions shared by the algorithm definitions."""

import numpy as np


def sphere(x: np.ndarray) -> float:
    return float(np.sum(x**2))


def ellipsoid(x: np.ndarray) -> float:
    n_dim = len(x)
    return float(np.sum([(1000 ** (i / (n_dim - 1)) * x[i]) ** 2 for i in range(n_dim)]))
