"""Residual-guided infill for continuous CMA-ES (Yu et al., arXiv:2608.22862)."""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from ._cma import CMA


def _fit(
    points: np.ndarray, residuals: np.ndarray, damping: float
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return a Gauss-Newton proposal and a unit-trace exploration factor."""
    if np.all(residuals == residuals[0]):
        return None, None
    # Standardize the ridge regression, then undo the scaling for the step.
    scale = points.std(axis=0) + 1e-9
    z = (points - points.mean(axis=0)) / scale
    lhs = z.T @ z + np.eye(z.shape[1])
    rhs = z.T @ (residuals - residuals.mean(axis=0))
    jac = np.linalg.solve(lhs, rhs).T / scale
    if not np.any(jac):
        return None, None

    # Reuse the eigensystem for both proposals, without forming an inverse.
    values, axes = np.linalg.eigh(jac.T @ jac)
    weights = 1.0 / (np.maximum(values, 0.0) + damping)
    best = np.argmin(np.sum(residuals**2, axis=1))
    gradient = jac.T @ residuals[best]
    step = axes @ (weights * (axes.T @ gradient))
    factor = axes * np.sqrt(weights / weights.sum())
    return points[best] - step, factor


class JANUS:
    """Use the residuals of a least-squares objective to guide CMA-ES.

    Wrap a fresh CMA instance. Call ask() once per population member and
    tell() once with all (point, residual_vector) pairs. The host ranks
    points by the sum of squared residuals. For nonnegative loss terms,
    pass their square roots. Keep the residual order fixed across evaluations.

    The first fit uses at least half a window. On each fit, one slot is
    reserved for a damped Gauss-Newton step. A fraction of the population
    explores using the same local model, including between fits. At least
    one slot is always left to CMA. No extra objective calls are required.

    Args:
        optimizer: A continuous CMA optimizer, including its bounds and seed.
        window: Number of recent observations retained (default max(80, 4 * population_size)).
        interval: Number of generations between fits.
        fraction: Fraction of slots for exploration (0 for refinement only).
        damping: Positive regularization of the local curvature matrix.

    Reference:
        Yu et al., JANUS: Online Jacobian-Aligned Infill for Black-Box
        Optimization, https://arxiv.org/abs/2608.22862.
    """

    def __init__(
        self,
        optimizer: CMA,
        *,
        window: Optional[int] = None,
        interval: int = 4,
        fraction: float = 0.4,
        damping: float = 1.0,
    ) -> None:
        size = optimizer.population_size
        if size < 2:
            raise ValueError("JANUS requires a population of at least two")
        if window is None:
            window = max(80, 4 * size)
        if not isinstance(window, int) or window < size:
            raise ValueError("window must hold at least one population")
        if not isinstance(interval, int) or interval < 1:
            raise ValueError("interval must be a positive integer")
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be between zero and one")
        if not np.isfinite(damping) or damping <= 0:
            raise ValueError("damping must be finite and positive")

        self.optimizer = optimizer
        self._history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=window)
        self._start = max(size, (window + 1) // 2)
        self._interval = interval
        self._explore = min(round(size * fraction), size - 2)
        self._damping = damping
        self._asked = 0
        self._proposal: Optional[np.ndarray] = None
        self._factor: Optional[np.ndarray] = None

    @property
    def population_size(self) -> int:
        return self.optimizer.population_size

    @property
    def generation(self) -> int:
        return self.optimizer.generation

    def should_stop(self) -> bool:
        return self.optimizer.should_stop()

    def ask(self) -> np.ndarray:
        """Draw one candidate, including any reserved for model-based infill."""
        if self._asked >= self.population_size:
            raise RuntimeError("Call tell() before asking for the next generation")
        self._asked += 1
        host = self.optimizer
        if self._asked == 1 and self._proposal is not None:
            x = self._proposal
        elif self._asked > self.population_size - self._explore and self._factor is not None:
            # Match the trace of the current sampling covariance before clipping.
            noise = self._factor @ host._rng.randn(host.dim)
            x = host.mean + host._sigma * np.sqrt(np.trace(host._C)) * noise
        else:
            return host.ask()

        # Limit external samples in the host's whitened coordinates.
        axes, scales = host._eigen_decomposition()
        dx = x - host.mean
        norm = np.linalg.norm((axes.T @ dx) / scales) / host._sigma
        if not np.isfinite(norm):
            return host.ask()
        if norm > np.sqrt(host.dim):
            x = host.mean + dx * (np.sqrt(host.dim) / norm)
        return host._repair_infeasible_params(x.copy())

    def tell(self, solutions: list[tuple[np.ndarray, np.ndarray]]) -> None:
        """Report a complete population of points and finite residual vectors."""
        if len(solutions) != self.population_size or self._asked != self.population_size:
            raise ValueError("ask and tell must cover one complete population")
        points = np.asarray([x for x, _ in solutions], dtype=float)
        errors = np.asarray([r for _, r in solutions], dtype=float)
        if (
            points.shape != (self.population_size, self.optimizer.dim)
            or not np.isfinite(points).all()
        ):
            raise ValueError("invalid points")
        if (
            errors.ndim != 2
            or errors.shape[1] == 0
            or (self._history and errors.shape[1] != len(self._history[-1][1]))
        ):
            raise ValueError("expected nonempty residual vectors of constant length")
        with np.errstate(over="ignore", invalid="ignore"):
            scores = np.sum(errors**2, axis=1)
        if not np.isfinite(scores).all():
            raise ValueError("sum of squared residuals must be finite")

        # CMA.tell sorts its input. Keep each residual paired with its original point.
        self.optimizer.tell([(x, float(score)) for x, score in zip(points, scores)])
        self._history.extend(zip(points, errors))
        self._asked = 0
        self._proposal = None
        if len(self._history) >= self._start and self.generation % self._interval == 0:
            xs, rs = zip(*self._history)
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    self._proposal, self._factor = _fit(
                        np.asarray(xs), np.asarray(rs), self._damping
                    )
            except (np.linalg.LinAlgError, FloatingPointError):
                # A bad local model should not interrupt the underlying optimizer.
                self._proposal, self._factor = None, None
