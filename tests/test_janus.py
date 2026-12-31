from unittest import TestCase
from unittest.mock import patch

import numpy as np

from cmaes import CMA, JANUS
from cmaes._janus import _fit


def make_cma():
    return CMA(mean=np.zeros(2), sigma=0.5, seed=19, population_size=6)


class TestJANUS(TestCase):
    def test_shared_metric(self):
        x = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
        residuals = x * [4, 1] - [3, 0]
        proposal, factor = _fit(x, residuals, 1.0)
        j = np.diag([4.0, 1.0])
        inverse = np.linalg.inv(j.T @ j + np.eye(2))
        np.testing.assert_allclose(proposal, [0.75, 0.0], atol=1e-13)
        np.testing.assert_allclose(factor @ factor.T, inverse / np.trace(inverse), atol=1e-13)

    def test_automatic_damping_is_independent_of_residual_units(self):
        x = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
        errors = x * [4, 1] - [3, 0] + 0.2 * x**2
        point, factor = _fit(x, errors, None)
        self.assertIsNotNone(factor)
        for scale in (1e-120, 1000, 1e120):
            other, scaled = _fit(x, errors * scale, None)
            np.testing.assert_allclose(other, point, atol=1e-12)
            np.testing.assert_allclose(scaled @ scaled.T, factor @ factor.T, atol=1e-12)

    def test_projected_step_before_full_rank(self):
        x = np.array([[0, 0, 2], [1, 0, 2], [0, 1, 2], [0, 1, 2]], dtype=float)
        errors = x[:, :2] - [0.25, 0.5]
        for scale in [1e-120, 1.0, 1e120]:
            proposal, factor = _fit(x, scale * errors, 1.0)
            np.testing.assert_allclose(proposal, [0.25, 0.5, 2.0], atol=1e-13)
            self.assertIsNone(factor)

    def test_constant_and_exact_data(self):
        x = np.array([[1.0], [2.0], [3.0]])
        for errors in [np.ones_like(x), x - 2.0]:
            self.assertEqual(_fit(x, errors, 1.0), (None, None))

    def test_warmup_matches_cma(self):
        baseline = make_cma()
        guided = JANUS(make_cma(), interval=4)
        for _ in range(4):
            points = [guided.ask() for _ in range(guided.population_size)]
            np.testing.assert_array_equal(points, [baseline.ask() for _ in points])
            residuals = [x - [1, -2] for x in points]
            baseline.tell([(x, float(np.sum(r**2))) for x, r in zip(points, residuals)])
            guided.tell(list(zip(points, residuals)))
            np.testing.assert_array_equal(guided.optimizer.mean, baseline.mean)
            self.assertEqual(guided.should_stop(), baseline.should_stop())

    def test_infill_schedule(self):
        host = make_cma()
        guided = JANUS(host, window=6, interval=2, fraction=0.5)
        with patch.object(host, "ask", wraps=host.ask) as draw:
            # Two native generations, one refinement + three exploration
            # slots, then exploration alone between consecutive fits.
            for generation, count in enumerate([6, 6, 2, 3], start=1):
                draw.reset_mock()
                xs = [guided.ask() for _ in range(6)]
                self.assertEqual(draw.call_count, count)
                guided.tell([(x, x - 0.1) for x in xs])
                self.assertEqual(guided.generation, generation)

    def test_bounded_and_reproducible(self):
        def run():
            host = CMA(
                mean=np.ones(2) / 2,
                sigma=0.3,
                seed=7,
                bounds=np.array([[0.0, 1.0]] * 2),
            )
            search = JANUS(host, window=host.population_size, interval=1)
            for _ in range(12):
                xs = [search.ask() for _ in range(host.population_size)]
                self.assertTrue(np.all((np.array(xs) >= 0) & (np.array(xs) <= 1)))
                search.tell([(x, np.array([x.sum() - 5])) for x in xs])
            return xs

        np.testing.assert_array_equal(run(), run())

    def test_refinement_is_clipped_in_cma_coordinates(self):
        host = make_cma()
        search = JANUS(host, window=6, interval=1, fraction=0.0)
        xs = [search.ask() for _ in range(6)]
        search.tell([(x, x - 1e4) for x in xs])
        step = search.ask() - host.mean
        axes, scales = host._eigen_decomposition()
        norm = np.linalg.norm((axes.T @ step) / scales) / host._sigma
        self.assertAlmostEqual(norm, np.sqrt(host.dim))

    def test_failed_fit_falls_back_to_cma(self):
        host = make_cma()
        search = JANUS(host, window=6, interval=1)
        xs = [search.ask() for _ in range(6)]
        search.tell([(x, x) for x in xs])
        xs = [search.ask() for _ in range(6)]
        with patch("cmaes._janus._fit", side_effect=np.linalg.LinAlgError):
            search.tell([(x, x) for x in xs])
        with patch.object(host, "ask", wraps=host.ask) as draw:
            xs = [search.ask() for _ in range(6)]
            self.assertEqual(draw.call_count, 6)
            search.tell([(x, np.full(2, 0.1)) for x in xs])
            search.ask()
            self.assertEqual(draw.call_count, 7)

    def test_invalid_population_can_be_retried(self):
        search = JANUS(make_cma())
        for generation in range(2):
            xs = [search.ask() for _ in range(6)]
            with self.assertRaises(RuntimeError):
                search.ask()
            with self.assertRaises(ValueError):
                search.tell([(x, x) for x in xs[:-1]])
            for invalid in [0.5, [], [np.nan, 1.0], [1e300, 2.0]]:
                with self.assertRaises(ValueError):
                    search.tell([(x, invalid) for x in xs])
            if generation:
                with self.assertRaises(ValueError):
                    search.tell([(x, np.ones(3)) for x in xs])
            self.assertEqual(search.generation, generation)
            search.tell([(x, x) for x in xs])

    def test_parameters(self):
        for invalid in [dict(window=5), dict(interval=0), dict(fraction=1.1), dict(damping=0)]:
            with self.assertRaises(ValueError):
                JANUS(make_cma(), **invalid)
