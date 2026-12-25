"""Record optimization trajectories with the cmaes package on PYTHONPATH."""

from __future__ import annotations

import argparse
import json

import numpy as np

from algorithms import SCHEMA_VERSION, Algorithm, Measurement, Scenario
from algorithms import copy_array, load_algorithm, stack_arrays


def _record(algorithm: Algorithm, scenario: Scenario) -> dict[str, np.ndarray]:
    optimizer = scenario.create_optimizer()
    records: dict[str, list[np.ndarray]] = {item.name: [] for item in algorithm.measurements}
    state_items = tuple(item for item in algorithm.measurements if item.kind == "state")
    step_items = tuple(item for item in algorithm.measurements if item.kind != "state")

    def record_values(items: tuple[Measurement, ...], values: dict[str, np.ndarray]) -> None:
        if set(values) != {item.name for item in items}:
            raise ValueError(f"Unexpected measurement keys: {list(values)}")
        for item in items:
            records[item.name].append(copy_array(values[item.name], item.ndim))

    record_values(state_items, algorithm.get_state(optimizer))
    stop_reason = "max_iterations"
    for iteration in range(1, scenario.n_iterations + 1):
        record_values(step_items, algorithm.step(optimizer, scenario.objective))
        record_values(state_items, algorithm.get_state(optimizer))
        if algorithm.should_stop(optimizer):
            stop_reason = "should_stop"
            break

    result = {f"{scenario.name}/{name}": stack_arrays(xs) for name, xs in records.items()}
    result[f"{scenario.name}/stop_reason"] = np.array(stop_reason)
    result[f"{scenario.name}/n_iterations"] = np.array(iteration)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm")
    parser.add_argument("output", nargs="?")
    parser.add_argument("--requirements", action="store_true")
    args = parser.parse_args()
    if args.requirements == (args.output is not None):
        parser.error("Specify either an output file or --requirements")
    try:
        algorithm = load_algorithm(args.algorithm)
    except ValueError as e:
        parser.error(str(e))
    if args.requirements:
        # Read dependencies before importing the optimizer or optional libraries.
        for requirement in algorithm.requirements:
            print(requirement)
        return

    import cmaes

    print(f"cmaes: {cmaes.__file__}")
    print(f"NumPy: {np.__version__}")
    metadata = {
        "version": SCHEMA_VERSION,
        "algorithm": algorithm.name,
        "scenarios": [scenario.name for scenario in algorithm.scenarios],
        "measurements": [item._asdict() for item in algorithm.measurements],
    }
    records = {"algorithm": np.array(algorithm.name), "metadata": np.array(json.dumps(metadata))}
    for scenario in algorithm.scenarios:
        print(f"Recording {scenario.name}", flush=True)
        try:
            records.update(_record(algorithm, scenario))
        except Exception as e:
            raise RuntimeError(f"Failed to record {scenario.name}") from e

    np.savez_compressed(args.output, **records)


if __name__ == "__main__":
    main()
