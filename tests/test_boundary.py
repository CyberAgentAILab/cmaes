import numpy as np
from unittest import TestCase
import pytest
from cmaes import CMA, CatCMA, CatCMAwM, SepCMA


CMA_CLASSES = [CMA, SepCMA]


class TestCMABoundary(TestCase):
    def test_valid_dimension(self):
        for CmaClass in CMA_CLASSES:
            with self.subTest(f"Class: {CmaClass.__name__}"):
                CmaClass(mean=np.zeros(2), sigma=1.3, bounds=np.array([[-10, 10], [-10, 10]]))

    def test_invalid_dimension(self):
        for CmaClass in CMA_CLASSES:
            with self.subTest(f"Class: {CmaClass.__name__}"):
                with self.assertRaises(AssertionError):
                    CmaClass(mean=np.zeros(2), sigma=1.3, bounds=np.array([-10, 10]))

    def test_mean_located_out_of_bounds(self):
        mean = np.zeros(5)
        bounds = np.empty(shape=(5, 2))
        bounds[:, 0], bounds[:, 1] = 1.0, 5.0
        for CmaClass in CMA_CLASSES:
            with self.subTest(f"Class: {CmaClass.__name__}"):
                with self.assertRaises(AssertionError):
                    CmaClass(mean=mean, sigma=1.3, bounds=bounds)

    def test_set_valid_bounds(self):
        for CmaClass in CMA_CLASSES:
            with self.subTest(f"Class: {CmaClass.__name__}"):
                optimizer = CmaClass(mean=np.zeros(2), sigma=1.3)
                optimizer.set_bounds(bounds=np.array([[-10, 10], [-10, 10]]))

    def test_set_invalid_bounds(self):
        for CmaClass in CMA_CLASSES:
            with self.subTest(f"Class: {CmaClass.__name__}"):
                optimizer = CmaClass(mean=np.zeros(2), sigma=1.3)
                with self.assertRaises(AssertionError):
                    optimizer.set_bounds(bounds=np.array([-10, 10]))

    def test_set_bounds_which_does_not_contain_mean(self):
        for CmaClass in CMA_CLASSES:
            with self.subTest(f"Class: {CmaClass.__name__}"):
                optimizer = CmaClass(mean=np.zeros(2), sigma=1.3)
                bounds = np.empty(shape=(5, 2))
                bounds[:, 0], bounds[:, 1] = 1.0, 5.0
                with self.assertRaises(AssertionError):
                    optimizer.set_bounds(bounds)


@pytest.mark.parametrize("optimizer_class", [CatCMA, CatCMAwM])
@pytest.mark.parametrize("categories", [(0, 0), (1, 2)])
@pytest.mark.parametrize("dtype", [float, int])
def test_categorical_boundary_probabilities(optimizer_class, categories, dtype):
    probabilities = np.zeros((2, 3), dtype=dtype)
    probabilities[np.arange(2), categories] = 1
    original = probabilities.copy()

    if optimizer_class is CatCMA:
        optimizer = CatCMA(
            mean=np.zeros(2), sigma=1, cat_num=np.array([2, 3]), cat_param=probabilities, seed=4
        )
    else:
        optimizer = CatCMAwM(
            x_space=[[-20, 20], [-20, 20]], c_space=[2, 3], cat_param=probabilities, seed=4
        )

    with np.errstate(divide="raise", invalid="raise"):
        for generation in range(4):
            solutions = []
            for _ in range(optimizer.population_size):
                solution = optimizer.ask()
                x, c = solution if optimizer_class is CatCMA else (solution.x, solution.c)
                np.testing.assert_array_equal(c.sum(axis=1), [1, 1])
                assert not c[0, 2]
                if generation == 0:
                    np.testing.assert_array_equal(c, original)
                solutions.append((solution, float(x @ x + np.argmax(c[0]))))
            optimizer.tell(solutions)

    np.testing.assert_array_equal(probabilities, original)
