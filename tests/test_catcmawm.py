import numpy as np
from unittest import TestCase

from cmaes import CatCMAwM


def _tell_once(optimizer: CatCMAwM) -> None:
    solutions = []
    for _ in range(optimizer.population_size):
        solution = optimizer.ask()
        assert solution.x is not None
        solutions.append((solution, float(np.sum(solution.x**2))))
    optimizer.tell(solutions)


class TestCatCMAwM(TestCase):
    def test_initial_arrays_are_copied(self) -> None:
        mean = np.zeros(2)
        cov = np.eye(2)
        cat_param = np.array([[0.5, 0.5]])
        optimizer = CatCMAwM(
            x_space=[[-5, 5], [-5, 5]],
            c_space=[2],
            mean=mean,
            sigma=1.0,
            cov=cov,
            cat_param=cat_param,
            seed=0,
        )

        _tell_once(optimizer)

        # tell() updates the mean and categorical parameters in place; those
        # updates must not leak into the caller's arrays.
        np.testing.assert_array_equal(mean, np.zeros(2))
        np.testing.assert_array_equal(cov, np.eye(2))
        np.testing.assert_array_equal(cat_param, np.array([[0.5, 0.5]]))

    def test_caller_mutation_does_not_change_optimizer(self) -> None:
        mean = np.zeros(2)
        optimizer = CatCMAwM(x_space=[[-5, 5], [-5, 5]], mean=mean, sigma=1.0, seed=0)
        mean[:] = 100.0
        _tell_once(optimizer)
        self.assertTrue(np.all(np.abs(optimizer._mean) < 5))

    def test_integer_and_read_only_mean(self) -> None:
        for mean in (np.array([0, 0]), np.zeros(2)):
            mean.setflags(write=False)
            optimizer = CatCMAwM(x_space=[[-5, 5], [-5, 5]], mean=mean, sigma=1.0, seed=0)
            _tell_once(optimizer)
