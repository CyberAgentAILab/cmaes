"""Residual-guided infill for continuous CMA-ES (Yu et al., arXiv:2608.22862)."""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from ._cma import CMA


def _fit(
    points: np.ndarray, residuals: np.ndarray, damping: Optional[float]
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Fit a projected step and, with full coverage, an exploration factor."""
    # Center on an inverse-error-weighted average so that each observation
    # contributes equally in norm, without discarding residual signs.
    magnitude = np.max(np.abs(residuals))
    if magnitude == 0 or np.all(residuals == residuals[0]):
        return None, None
    errors = residuals / magnitude
    norms = np.linalg.norm(errors, axis=1)
    if norms.min() == 0:
        return None, None
    weights = norms.min() / norms
    weights /= weights.sum()
    dx = points - points[0]
    dr = errors - errors[0]
    dx -= weights @ dx
    dr -= weights @ dr

    # Restrict the inverse to parameter directions the samples identify.
    u, s, vt = np.linalg.svd(dx, full_matrices=False)
    rank = np.count_nonzero(s > max(dx.shape) * np.finfo(float).eps * s[0])
    if not rank:
        return None, None
    response = u[:, :rank].T @ dr
    # Ignore roundoff when the observed change is orthogonal to the fit.
    cutoff = max(dr.shape) * np.finfo(float).eps * np.linalg.norm(dr)
    left, gain, right = np.linalg.svd(response, full_matrices=False)
    keep = gain > cutoff
    if not np.any(keep):
        return None, None
    coeff = left[:, keep] @ ((right[keep] @ (weights @ errors)) / gain[keep])
    proposal = weights @ points - (coeff * s[:rank]) @ vt[:rank]
    if rank < points.shape[1]:
        return proposal, None
    jac = (response.T / s) @ vt
    if damping is not None:
        jac *= magnitude
    values, axes = np.linalg.eigh(jac.T @ jac)
    values = np.maximum(values, 0.0)
    if damping is None:
        # Relative damping keeps the sampling shape independent of residual units.
        unexplained = dr - u @ response
        ratio = np.sum(unexplained**2) / np.sum(dr**2)
        damping = max(1e-6, ratio) * values.mean()
    weights = 1.0 / (values + damping)
    return proposal, axes * np.sqrt(weights / weights.sum())


class JANUS:
    """Use the residuals of a least-squares objective to guide CMA-ES.

    Wrap a fresh CMA instance. Call ask() once per population member and
    tell() once with all (point, residual_vector) pairs. The host ranks
    points by the sum of squared residuals. For nonnegative loss terms,
    pass their square roots. Keep the residual order fixed across evaluations.

    Each fit uses one slot for a least-squares step in the directions
    spanned by recent samples. Once these span the parameter space, a
    fraction of the population also explores using the fitted metric. At least
    one slot is always left to CMA. No extra objective calls are required.

    Args:
        optimizer: A continuous CMA optimizer, including its bounds and seed.
        window: Number of recent observations retained (default max(80, 4 * population_size)).
        interval: Number of generations between fits.
        fraction: Fraction of slots for exploration (0 for refinement only).
        damping: By default use the unexplained fraction of residual variation
            times the mean curvature, with a relative floor of 1e-6. A positive
            value fixes the damping in the original residual units.

    Reference:
        Yu et al., JANUS: Online Jacobian-Aligned Infill for Black-Box
        Optimization, https://arxiv.org/abs/2608.22862.
    """

    def __init__(
        self,
        optimizer: CMA,
        *,
        window: Optional[int] = None,
        interval: int = 1,
        fraction: float = 0.4,
        damping: Optional[float] = None,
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
        if damping is not None and (not np.isfinite(damping) or damping <= 0):
            raise ValueError("damping must be finite and positive")

        self.optimizer = optimizer
        self._history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=window)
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
        if self.generation % self._interval == 0:
            xs, rs = zip(*self._history)
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    self._proposal, self._factor = _fit(
                        np.asarray(xs), np.asarray(rs), self._damping
                    )
            except (np.linalg.LinAlgError, FloatingPointError):
                # A bad local model should not interrupt the underlying optimizer.
                self._proposal, self._factor = None, None
