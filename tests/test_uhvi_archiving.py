import numpy as np
from unittest import TestCase
from cmaes._uhvi_archiving import UHVIArchive2D


class TestUHVIArchive2D(TestCase):
    def test_uhvi(self):
        # (front, point, reference point, expected value).
        # The expected values agree with moarchiving 1.1.0.
        cases = [
            ([[1, 6], [6, 2]], [3, 3], [7, 7], 9.0),
            # front outside the reference domain
            ([[1, 20], [20, 1]], [5, 5], [10, 10], 25.0),
            ([[6, 6], [8, 4]], [9, 0], [7, 7], -2.0),
            # point weakly dominated by the front
            ([[1, 6], [6, 2]], [6, 6], [7, 7], 0.0),
            ([[2, 5], [5, 2]], [5, 5], [10, 10], 0.0),
        ]
        for front, point, ref, expected in cases:
            with self.subTest(front=front, point=point):
                archive = UHVIArchive2D(np.array(front))
                self.assertEqual(archive.uhvi(np.array(point), np.array(ref)), expected)
