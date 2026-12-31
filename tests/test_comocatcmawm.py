import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from unittest import TestCase
from cmaes import COMOCatCMAwM


class TestCOMOCatCMAwM(TestCase):
    def test_x_space_is_not_modified(self):
        x_space = np.array([[-np.inf, np.inf], [-np.inf, 100.0], [0.0, np.inf]])
        expected = x_space.copy()

        optimizer = COMOCatCMAwM(x_space=x_space, seed=0)

        assert_array_equal(x_space, expected)
        assert_array_equal(optimizer.kernels[0]._x_space, expected)

    def test_initial_standard_deviation(self):
        optimizer = COMOCatCMAwM(x_space=[[0, 200]], z_space=[[0, 1, 2]], seed=0)

        for kernel in optimizer.kernels:
            std = kernel._sigma * np.sqrt(np.diag(kernel._C))
            # width / 6 (continuous), width / 5 (integer)
            assert_allclose(std, [200 / 6, 2 / 5])
