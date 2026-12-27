"""Benchmarks and measurements for CMA."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from algorithms import Algorithm, Measurement, Scenario, ask_and_tell
from benchmarks._functions import ellipsoid, sphere

if TYPE_CHECKING:
    from cmaes import CMA


N_DIM = 5
SEED = 0


def _create_cma() -> CMA:
    from cmaes import CMA

    return CMA(mean=3 * np.ones(N_DIM), sigma=2.0, seed=SEED)


def _create_bounded_cma() -> CMA:
    from cmaes import CMA

    bounds = np.tile([-5.0, 5.0], (N_DIM, 1))
    # Exercise both rejection and repair even in a low-dimensional space.
    return CMA(mean=3 * np.ones(N_DIM), sigma=2.0, bounds=bounds, n_max_resampling=1, seed=SEED)


def _get_state(optimizer: CMA) -> dict[str, np.ndarray]:
    # Read the state without calling the optimizer's cached eigendecomposition.
    eigenvalues = np.linalg.eigvalsh(optimizer._sigma**2 * optimizer._C)
    return {"mean": optimizer.mean, "eigenvalues": eigenvalues}


ALGORITHM = Algorithm(
    name="CMA",
    scenarios=(
        Scenario("Sphere", _create_cma, sphere),
        Scenario("Bounded Sphere", _create_bounded_cma, sphere),
        Scenario("Ellipsoid", _create_cma, ellipsoid),
        Scenario("Bounded Ellipsoid", _create_bounded_cma, ellipsoid),
    ),
    measurements=(
        Measurement("x", "population"),
        Measurement("mean"),
        Measurement("eigenvalues"),
    ),
    step=partial(ask_and_tell, ask_names=("x",)),
    get_state=_get_state,
)
