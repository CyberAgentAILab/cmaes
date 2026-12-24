import numpy as np
import pytest

from cmaes import XNES


@pytest.mark.parametrize("dim,population_size", [(2, 6), (8, 12)])
def test_tell_reuses_coordinate_transform(monkeypatch, dim, population_size):
    optimizer = XNES(
        mean=np.linspace(-1.0, 1.0, dim),
        sigma=0.7,
        seed=42,
        population_size=population_size,
    )
    inv = np.linalg.inv
    solve = np.linalg.solve
    for generation in range(3):
        solutions = [(x, float(x @ x)) for x in (optimizer.ask() for _ in range(population_size))]
        ordered = sorted(solutions, key=lambda s: s[1])
        transform = inv(optimizer._sigma * optimizer._B)
        z = np.array([transform @ (x - optimizer._mean) for x, _ in ordered])
        weights = optimizer._weights
        gradient_mean = np.sum(weights[:, None] * z, axis=0)
        gradient_matrix = np.sum(
            [w * (np.outer(row, row) - np.eye(dim)) for w, row in zip(weights, z)],
            axis=0,
        )
        gradient_sigma = np.trace(gradient_matrix) / dim
        gradient_B = gradient_matrix - gradient_sigma * np.eye(dim)

        expected_mean = optimizer._mean + optimizer._eta_mean * optimizer._sigma * (
            optimizer._B @ gradient_mean
        )
        expected_sigma = optimizer._sigma * np.exp(optimizer._eta_sigma * gradient_sigma / 2)
        eigenvalues, eigenvectors = np.linalg.eigh(optimizer._eta_B * gradient_B / 2)
        expected_B = optimizer._B @ (eigenvectors @ np.diag(np.exp(eigenvalues)) @ eigenvectors.T)

        calls = []

        def counted_inv(*args, **kwargs):
            calls.append("inv")
            return inv(*args, **kwargs)

        def counted_solve(*args, **kwargs):
            calls.append("solve")
            return solve(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(np.linalg, "inv", counted_inv)
            patch.setattr(np.linalg, "solve", counted_solve)
            optimizer.tell(solutions)

        np.testing.assert_allclose(optimizer._mean, expected_mean, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(optimizer._sigma, expected_sigma, rtol=1e-12)
        np.testing.assert_allclose(optimizer._B, expected_B, rtol=1e-12, atol=1e-12)
        assert optimizer.generation == generation + 1
        assert len(calls) <= 1
