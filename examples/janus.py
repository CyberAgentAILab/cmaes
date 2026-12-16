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
    best_error = np.inf
    best_params = None
    for _ in range(50):
        solutions = []
        for _ in range(optimizer.population_size):
            x = optimizer.ask()
            residuals = x[0] * np.exp(-x[1] * times) - observations
            solutions.append((x, residuals))
            error = float(residuals @ residuals)
            if error < best_error:
                best_error, best_params = error, x
        optimizer.tell(solutions)
        if optimizer.should_stop():
            break

    print(f"Amplitude and decay rate: {best_params}")
    print(f"Sum of squared residuals: {best_error:.3g}")


if __name__ == "__main__":
    main()
