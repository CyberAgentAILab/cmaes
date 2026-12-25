"""Benchmarks and measurements for CMA with Margin."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from algorithms import Algorithm, Measurement, Scenario, ask_and_tell
from benchmarks._functions import ellipsoid, sphere

if TYPE_CHECKING:
    from cmaes import CMAwM


N_DIM = 5
N_RDIM = 2
N_ZDIM = N_DIM - N_RDIM
SEED = 0


def sphere_onemax(x: np.ndarray) -> float:
    return sphere(x[:N_RDIM]) + float(np.sum(1 - x[N_RDIM:]))


def ellipsoid_onemax(x: np.ndarray) -> float:
    return ellipsoid(x[:N_RDIM]) + float(np.sum(1 - x[N_RDIM:]))


def _create_cmawm_binary() -> CMAwM:
    from cmaes import CMAwM

    bounds = np.concatenate(
        [np.tile([-np.inf, np.inf], (N_RDIM, 1)), np.tile([0.0, 1.0], (N_ZDIM, 1))]
    )
    steps = np.concatenate([np.zeros(N_RDIM), np.ones(N_ZDIM)])
    mean = np.concatenate([3 * np.ones(N_RDIM), 0.5 * np.ones(N_ZDIM)])
    return CMAwM(mean=mean, sigma=2.0, bounds=bounds, steps=steps, seed=SEED)


def _create_cmawm_integer() -> CMAwM:
    from cmaes import CMAwM

    bounds = np.concatenate(
        [np.tile([-np.inf, np.inf], (N_RDIM, 1)), np.tile([-10.0, 10.0], (N_ZDIM, 1))]
    )
    steps = np.concatenate([np.zeros(N_RDIM), np.ones(N_ZDIM)])
    return CMAwM(mean=5 * np.ones(N_DIM), sigma=2.0, bounds=bounds, steps=steps, seed=SEED)


def _get_state(optimizer: CMAwM) -> dict[str, np.ndarray]:
    # _A stores the diagonal of the scaling matrix, not a dense matrix.
    sigma = optimizer._cma._sigma
    C = optimizer._cma._C
    A = optimizer._A
    eigenvalues = np.linalg.eigvalsh(sigma**2 * C * np.outer(A, A))
    return {"mean": optimizer.mean, "eigenvalues": eigenvalues}


ALGORITHM = Algorithm(
    name="CMAwM",
    scenarios=(
        Scenario("SphereOneMax", _create_cmawm_binary, sphere_onemax),
        Scenario("SphereInt", _create_cmawm_integer, sphere),
        Scenario("EllipsoidOneMax", _create_cmawm_binary, ellipsoid_onemax),
        Scenario("EllipsoidInt", _create_cmawm_integer, ellipsoid),
    ),
    measurements=(
        Measurement("x_for_eval", "population"),
        Measurement("x_for_tell", "population"),
        Measurement("mean"),
        Measurement("eigenvalues"),
    ),
    step=partial(ask_and_tell, ask_names=("x_for_eval", "x_for_tell")),
    get_state=_get_state,
)
