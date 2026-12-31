"""Estimate amplitude and decay rate from nine observations with JANUS."""

import numpy as np

from cmaes import CMA
from cmaes import JANUS


def main() -> None:
    times = np.linspace(0.0, 2.0, 9)
    observations = 2.0 * np.exp(-0.8 * times)
    optimizer = JANUS(
        CMA(
            mean=np.array([1.0, 1.5]),
            sigma=0.4,
            bounds=np.array([[0.0, 4.0], [0.0, 3.0]]),
            seed=42,
        )
    )
    budget, target = 300, 1e-6
    evaluations = 0
    best_error = np.inf
    best_params = None
    while evaluations + optimizer.population_size <= budget:
        points = np.array([optimizer.ask() for _ in range(optimizer.population_size)])
        amplitude, rate = points.T
        # One row per candidate, one column per observation.
        predictions = amplitude[:, None] * np.exp(-rate[:, None] * times)
        residuals = predictions - observations
        optimizer.tell(list(zip(points, residuals)))
        evaluations += len(points)

        scores = np.sum(residuals**2, axis=1)
        i = np.argmin(scores)
        if scores[i] < best_error:
            best_error, best_params = float(scores[i]), points[i]
        if best_error <= target or optimizer.should_stop():
            break

    print(f"Evaluations: {evaluations}")
    print(f"Amplitude and decay rate: {best_params}")
    print(f"Sum of squared residuals: {best_error:.3g}")


if __name__ == "__main__":
    main()
