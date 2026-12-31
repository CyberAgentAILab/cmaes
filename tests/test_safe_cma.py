import numpy as np
from numpy.testing import assert_allclose
from unittest import TestCase
from cmaes.safe_cma import SafeCMA


class TestSafeCMA(TestCase):
    def test_threshold_shift_invariance(self):
        # A constant added to a safety function and its threshold does not change the problem.
        seeds = -np.abs(np.random.RandomState(1).rand(10, 2)) - 0.1
        samples = []
        for shift in (0.0, 10.0):
            optimizer = SafeCMA(
                safe_seeds=seeds,
                seeds_evals=np.sum(seeds**2, axis=1),
                seeds_safe_evals=seeds + np.array([0.0, shift]),
                safety_threshold=np.array([0.0, shift]),
                sigma=1.0,
                seed=1,
            )
            samples.append(optimizer.ask())

        self.assertTrue(np.all(np.isfinite(samples)))
        assert_allclose(samples[0], samples[1])
