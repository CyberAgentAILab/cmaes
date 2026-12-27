"""Common benchmark interface and loader for the equivalence check."""

from __future__ import annotations

import importlib
import re

from typing import Any, Callable, NamedTuple

import numpy as np


SCHEMA_VERSION = 2
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_SCENARIO_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.\-]*")


class Measurement(NamedTuple):
    name: str
    kind: str = "state"
    label_prefix: str = "dim"

    @property
    def first_iteration(self) -> int:
        return 0 if self.kind == "state" else 1

    @property
    def ndim(self) -> int:
        if self.kind == "categorical_population":
            return 3
        return 2 if self.kind == "population" else 1


class Scenario(NamedTuple):
    name: str
    create_optimizer: Callable[[], Any]
    objective: Callable[..., float]
    n_iterations: int = 500


def should_stop(optimizer: Any) -> bool:
    return bool(optimizer.should_stop())


class Algorithm(NamedTuple):
    name: str
    scenarios: tuple[Scenario, ...]
    measurements: tuple[Measurement, ...]
    step: Callable[[Any, Callable[..., float]], dict[str, np.ndarray]]
    get_state: Callable[[Any], dict[str, np.ndarray]]
    should_stop: Callable[[Any], bool] = should_stop
    requirements: tuple[str, ...] = ()


def _check_name(name: str, pattern: re.Pattern[str]) -> bool:
    return isinstance(name, str) and pattern.fullmatch(name) is not None


def validate_names(
    name: str, scenarios: tuple[str, ...], measurements: tuple[Measurement, ...]
) -> None:
    if not _check_name(name, _NAME):
        raise ValueError(f"Invalid algorithm name: {name!r}")
    if not scenarios or len(set(scenarios)) != len(scenarios):
        raise ValueError("Scenario names must be nonempty and unique")
    if any(not _check_name(scenario, _SCENARIO_NAME) for scenario in scenarios):
        raise ValueError("Invalid scenario name")
    names = tuple(item.name for item in measurements)
    if not names or len(set(names)) != len(names):
        raise ValueError("Measurement names must be nonempty and unique")
    for item in measurements:
        if not _check_name(item.name, _NAME) or item.name in ("stop_reason", "n_iterations"):
            raise ValueError(f"Invalid measurement name: {item.name!r}")
        if item.kind not in ("state", "population", "categorical_population", "iteration"):
            raise ValueError(f"Invalid measurement kind: {item.kind!r}")
        if not _check_name(item.label_prefix, _NAME):
            raise ValueError(f"Invalid label prefix: {item.label_prefix!r}")


def load_algorithm(name: str) -> Algorithm:
    """Load only the selected benchmark module, without a central registry."""
    if not _check_name(name, _NAME):
        raise ValueError(f"Invalid algorithm name: {name!r}")
    module_name = f"benchmarks.{name.lower()}"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        if e.name != module_name:
            raise
        raise ValueError(f"No benchmark definition for {name!r}: {module_name}") from e
    algorithm = getattr(module, "ALGORITHM", None)
    if not isinstance(algorithm, Algorithm) or algorithm.name != name:
        raise ValueError(f"{module_name} must define ALGORITHM with name {name!r}")
    validate_names(name, tuple(s.name for s in algorithm.scenarios), algorithm.measurements)
    if any(s.n_iterations <= 0 for s in algorithm.scenarios):
        raise ValueError("Each scenario must run at least one iteration")
    if any(not r.strip() or "\n" in r or "\r" in r for r in algorithm.requirements):
        raise ValueError("Invalid dependency requirement")
    return algorithm


def is_numeric_dtype(dtype: np.dtype) -> bool:
    # Avoid floating-point types with platform-dependent padding bytes.
    return dtype.kind in "biu" or (dtype.kind == "f" and dtype.itemsize in (2, 4, 8))


def copy_array(x: np.ndarray, ndim: int) -> np.ndarray:
    if not isinstance(x, np.ndarray) or x.ndim != ndim or any(n == 0 for n in x.shape):
        raise ValueError(f"Expected a nonempty {ndim}-dimensional NumPy array")
    if not is_numeric_dtype(x.dtype) or not np.all(np.isfinite(x)):
        raise ValueError("Expected finite floating-point, integer, or boolean values")
    return x.copy()


def stack_arrays(xs: list[np.ndarray]) -> np.ndarray:
    """Stack arrays without changing their dtype, shape, or bit patterns."""
    if not xs:
        raise ValueError("No arrays to record")
    if any(x.dtype != xs[0].dtype or x.shape != xs[0].shape for x in xs):
        raise ValueError("Array dtype or shape changed within the run")
    result = np.empty((len(xs), *xs[0].shape), dtype=xs[0].dtype)
    for i, x in enumerate(xs):
        np.copyto(result[i], x, casting="no")
    return result


def ask_and_tell(
    optimizer: Any, objective: Callable[..., float], ask_names: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """Optional helper for optimizers returning x or (x_for_eval, x_for_tell).

    The first array is evaluated, and the last array is passed to tell().
    Other ask/tell interfaces can implement their own step function.
    """
    solutions = []
    population: dict[str, list[np.ndarray]] = {name: [] for name in ask_names}
    for _ in range(optimizer.population_size):
        xs = optimizer.ask()
        if not isinstance(xs, tuple):
            xs = (xs,)
        if len(xs) != len(ask_names):
            raise ValueError("Unexpected number of arrays returned by ask()")
        # Preserve the order and values before tell() can sort or modify them.
        for name, x in zip(ask_names, xs):
            population[name].append(copy_array(x, 1))
        value = objective(xs[0])
        if not np.isfinite(value):
            raise ValueError("Non-finite objective value")
        solutions.append((xs[-1], value))
    optimizer.tell(solutions)
    return {name: stack_arrays(xs) for name, xs in population.items()}
