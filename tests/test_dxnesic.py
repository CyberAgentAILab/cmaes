import numpy as np

from cmaes import DXNESIC


def test_tell_updates_distribution():
    # tell() used to raise TypeError on NumPy >= 2.4, because the expansion
    # ratios were computed as (1, 1) arrays and then passed to math.sqrt().
    optimizer = DXNESIC(mean=np.zeros(3), sigma=1.3, seed=1)
    initial_sigma = optimizer._sigma

    for _ in range(20):
        solutions = []
        for _ in range(optimizer.population_size):
            x = optimizer.ask()
            solutions.append((x, float(np.sum((x - 3.0) ** 2))))
        optimizer.tell(solutions)

    assert optimizer.generation == 20
    assert np.isfinite(optimizer._mean).all()
    assert np.isfinite(optimizer._B).all()
    assert np.isfinite(optimizer._sigma) and optimizer._sigma != initial_sigma
    assert np.linalg.norm(optimizer._mean - 3.0) < np.linalg.norm(np.zeros(3) - 3.0)
