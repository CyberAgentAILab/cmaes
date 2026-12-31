import numpy as np
from numpy.testing import assert_allclose
from unittest import TestCase
from cmaes import CatCMAwM


class TestCatCMAwMMargin(TestCase):
    def test_margin_does_not_depend_on_other_variables(self):
        for mean in (0.2, 0.8, 1.4):
            with self.subTest(mean=mean):
                results = []
                for other in ([0, 1], [0, 1, 2, 3]):
                    optimizer = CatCMAwM(
                        z_space=[[0, 1], other],
                        mean=np.array([mean, 1.0]),
                        cov=np.eye(2) * 0.3**2,
                        seed=0,
                    )
                    optimizer._margin_correction()
                    results.append([optimizer._mean[0], optimizer._A[0]])

                assert_allclose(results[0], results[1])
