"""Benchmarks and measurements for CatCMA with Margin."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np

from algorithms import Algorithm, Measurement, Scenario, copy_array, stack_arrays
from benchmarks._functions import ellipsoid, sphere

if TYPE_CHECKING:
    from cmaes import CatCMAwM


N_XDIM = 2
N_ZDIM = 2
N_CDIM = 2
N_DIM = N_XDIM + N_ZDIM
N_CATEGORIES = 5
N_ITERATIONS = 1000
SEED = 0


def sphere_int_com(x: np.ndarray, z: np.ndarray, c: np.ndarray) -> float:
    return sphere(np.concatenate([x, z])) + float(len(c) - np.sum(c[:, 0]))


def ellipsoid_int_clo(x: np.ndarray, z: np.ndarray, c: np.ndarray) -> float:
    return ellipsoid(np.concatenate([x, z])) + float(len(c) - np.sum(np.cumprod(c[:, 0])))


def _create_catcmawm(bounds: tuple[float, float] = (-np.inf, np.inf)) -> CatCMAwM:
    from cmaes import CatCMAwM

    x_space = [list(bounds) for _ in range(N_XDIM)]
    z_space = [list(range(-3, 4)) for _ in range(N_ZDIM)]
    c_space = [N_CATEGORIES] * N_CDIM
    mean = np.concatenate([3 * np.ones(N_XDIM), 2 * np.ones(N_ZDIM)])
    return CatCMAwM(
        x_space=x_space,
        z_space=z_space,
        c_space=c_space,
        mean=mean,
        sigma=2.0,
        cov=np.eye(N_DIM),
        seed=SEED,
    )


def _create_bounded_catcmawm() -> CatCMAwM:
    return _create_catcmawm((-5.0, 5.0))


def _step(optimizer: CatCMAwM, objective: Callable[..., float]) -> dict[str, np.ndarray]:
    solutions = []
    population: dict[str, list[np.ndarray]] = {name: [] for name in ("x", "z", "c", "v_raw")}
    for _ in range(optimizer.population_size):
        sol = optimizer.ask()
        assert sol.x is not None and sol.z is not None and sol.c is not None
        assert sol._v_raw is not None
        # Preserve the sampled arrays before tell() can sort or modify them.
        population["x"].append(copy_array(sol.x, 1))
        population["z"].append(copy_array(sol.z, 1))
        population["c"].append(copy_array(sol.c, 2))
        population["v_raw"].append(copy_array(sol._v_raw, 1))
        value = objective(sol.x, sol.z, sol.c)
        if not np.isfinite(value):
            raise ValueError("Non-finite objective value")
        solutions.append((sol, value))
    optimizer.tell(solutions)
    return {name: stack_arrays(xs) for name, xs in population.items()}


def _get_state(optimizer: CatCMAwM) -> dict[str, np.ndarray]:
    # _A stores the diagonal of the scaling matrix, not a dense matrix.
    sigma = optimizer._sigma
    C = optimizer._C
    A = optimizer._A
    eigenvalues = np.linalg.eigvalsh(sigma**2 * C * np.outer(A, A))
    return {
        "mean": optimizer._mean,
        "eigenvalues": eigenvalues,
        "q_1": optimizer._q[0],
        "q_2": optimizer._q[1],
    }


ALGORITHM = Algorithm(
    name="CatCMAwM",
    scenarios=(
        Scenario("SphereIntCOM", _create_catcmawm, sphere_int_com, N_ITERATIONS),
        Scenario("Bounded SphereIntCOM", _create_bounded_catcmawm, sphere_int_com, N_ITERATIONS),
        Scenario("EllipsoidIntCLO", _create_catcmawm, ellipsoid_int_clo, N_ITERATIONS),
        Scenario(
            "Bounded EllipsoidIntCLO", _create_bounded_catcmawm, ellipsoid_int_clo, N_ITERATIONS
        ),
    ),
    measurements=(
        Measurement("x", "population"),
        Measurement("z", "population"),
        Measurement("c", "categorical_population"),
        Measurement("v_raw", "population"),
        Measurement("mean"),
        Measurement("eigenvalues"),
        Measurement("q_1", label_prefix="category"),
        Measurement("q_2", label_prefix="category"),
    ),
    step=_step,
    get_state=_get_state,
)
