"""Compare recorded trajectories and write a GitHub-flavored Markdown report."""

from __future__ import annotations

import argparse
import colorsys
import json
import math

from typing import NamedTuple

import numpy as np

from algorithms import SCHEMA_VERSION, Measurement, is_numeric_dtype, validate_names


COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd")
# These colors are readable on both the light and dark backgrounds of GitHub.
TEXT_COLOR = "#767676"
GRID_COLOR = "#80808036"
ZERO_COLOR = "#808080b0"

# GitHub may render charts inside a closed <details> element, where Mermaid 12 measures every
# text as 0 px. The paddings below therefore reserve enough space for the texts by themselves.
CHART_CONFIG = {
    "width": 1300,
    "height": 600,
    "plotReservedSpacePercent": 60,
    "titleFontSize": 16,
    "showLegend": True,
    "legendFontSize": 12,
    "legendPadding": 132,  # Room for a ten-letter prefix and a numeric suffix.
    "xAxis": {
        "labelFontSize": 12,
        "titleFontSize": 13,
        "titlePadding": 15,
        "tickWidth": 1,
        "showAxisLine": False,
    },
    # The built-in tick labels are hidden, and only their padding is used.
    "yAxis": {
        "labelFontSize": 1,
        "labelPadding": 32,
        "titleFontSize": 13,
        "showTick": False,
        "showAxisLine": False,
    },
}
# Approximate height of the plot area in pixels, used only to align the tick labels.
PLOT_HEIGHT = 510


class Comparison(NamedTuple):
    first_mismatch: int | None
    absolute_errors: np.ndarray | None


def _compare(base: np.ndarray, pr: np.ndarray, item: Measurement) -> Comparison:
    first_iteration = item.first_iteration
    ndim = item.ndim + 1
    for array in (base, pr):
        if array.ndim != ndim or any(n == 0 for n in array.shape):
            raise ValueError(f"{item.name}: expected a nonempty {ndim}-dimensional array")
        if not is_numeric_dtype(array.dtype):
            raise ValueError(f"{item.name}: expected numeric arrays")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{item.name}: non-finite values")
    if base.shape[1:] != pr.shape[1:]:
        return Comparison(first_iteration, None)

    n_iterations = min(len(base), len(pr))
    x_base = base[:n_iterations]
    x_pr = pr[:n_iterations]
    if base.dtype != pr.dtype:
        equal = np.zeros(x_base.shape, dtype=bool)
    else:
        # Compare bytes rather than floating-point values (including signed zeros).
        b = np.ascontiguousarray(x_base).view(np.uint8).reshape(*x_base.shape, base.itemsize)
        p = np.ascontiguousarray(x_pr).view(np.uint8).reshape(*x_pr.shape, pr.itemsize)
        equal = np.all(b == p, axis=-1)

    axes = tuple(range(1, ndim))
    violations = np.flatnonzero(~np.all(equal, axis=axes))
    first_mismatch = int(violations[0]) + first_iteration if len(violations) else None

    # These values are diagnostics only; they cannot affect bitwise equality.
    if item.kind == "categorical_population":
        # Reduce over both the population and the one-hot category axis.
        mismatches = np.any(~equal, axis=(1, 3)).astype(np.float64)
        return Comparison(first_mismatch, mismatches)

    # At least float64 avoids loss when subtracting float32 records.
    dtype = np.result_type(base.dtype, pr.dtype, np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        if base.dtype.kind in "biu" and pr.dtype.kind in "biu":
            # Subtract as Python integers so adjacent int64 values remain distinct.
            absolute_errors = np.abs(x_pr.astype(object) - x_base.astype(object)).astype(dtype)
        else:
            absolute_errors = np.abs(x_pr.astype(dtype) - x_base.astype(dtype))

    if item.kind == "population":
        # For each dimension and iteration, take the maximum over the population.
        absolute_errors = np.max(absolute_errors, axis=1)
    return Comparison(first_mismatch, absolute_errors)


def _format_cell(result: Comparison) -> str:
    return "✅" if result.first_mismatch is None else f"❌ ({result.first_mismatch})"


def _format_table(
    names: tuple[str, ...],
    results: dict[str, dict[str, Comparison]],
    stop_iterations: dict[str, tuple[int, int]],
) -> list[str]:
    lines = [
        "| scenario | " + " | ".join(names) + " | stop iteration (base) | stop iteration (PR) |",
        "|---|" + ":-:|" * (len(names) + 2),
    ]
    for scenario, items in results.items():
        cells = [scenario] + [_format_cell(items[name]) for name in names]
        cells += [str(n) for n in stop_iterations[scenario]]
        lines.append("| " + " | ".join(cells) + " |")
    return lines + [
        "",
        "✅: bitwise identical over common iterations, ❌ (n): first mismatch at iteration n",
    ]


def _get_log_ticks(exponents: np.ndarray) -> dict[int, str]:
    """Map y-coordinates in log10 units to tick labels; the lowest one is for exact zeros."""
    low = math.floor(float(np.min(exponents)))
    high = max(math.ceil(float(np.max(exponents))), low + 1)
    step = next(s for s in (1, 2, 5, 10, 20, 50, 100) if high - low <= 8 * s)
    low = math.floor(low / step) * step
    high = math.ceil(high / step) * step
    ticks = {low - step: "0"}
    ticks.update({y: f"1e{y}" if y != 0 else "1" for y in range(low, high + 1, step)})
    return ticks


def _format_tick_label(label: str) -> str:
    """Shift a centered point label to the left of the y-axis by appending blanks.

    The blanks are Mermaid entity codes for an em space, an en space (half as wide), and a
    zero-width space, which keeps the preceding blanks from being trimmed.
    """
    n_en = round(1.1 * len(label) + 3.4)
    return label + "#8195;" * (n_en // 2) + "#8194;" * (n_en % 2) + "#8203;"


def _format_chart(scenario: str, item: Measurement, result: Comparison) -> list[str]:
    name = item.name
    errors = result.absolute_errors
    lines = ["<details>", f"<summary>{name}</summary>", ""]
    if errors is None:
        return lines + ["No comparable data.", "", "</details>"]
    if not np.all(np.isfinite(errors)):
        # Mermaid XY charts cannot represent gaps or infinite values without inventing data.
        return lines + [
            "Non-finite error values; see the raw NPZ records.",
            "",
            "</details>",
        ]

    first_iteration = item.first_iteration
    last_iteration = first_iteration + len(errors) - 1
    transformed = errors
    ticks = {0: "0", 1: "1"}
    y_label = "absolute error"
    if item.kind == "categorical_population":
        y_label = "mismatch (0/1)"
    elif np.any(errors > 0):
        # Mermaid XY charts have no logarithmic axis, so plot the exponents on a linear axis.
        positive = errors > 0
        exponents = np.log10(errors[positive])
        ticks = _get_log_ticks(exponents)
        transformed = np.full(errors.shape, float(min(ticks)))
        transformed[positive] = exponents
        y_label = "absolute error (log scale)"
    n_dim = errors.shape[1]
    colors = list(COLORS[:n_dim])
    for i in range(len(colors), n_dim):
        rgb = colorsys.hsv_to_rgb((i * 0.61803398875) % 1, 0.75, 0.8)
        colors.append("#%02x%02x%02x" % tuple(round(v * 255) for v in rgb))
    names = [f"{item.label_prefix} {i + 1}" for i in range(n_dim)]

    # Mermaid cannot customize tick labels either. Unnamed lines, which are not listed in the
    # legend, draw them instead: a horizontal line for each tick, and a single invisible point
    # with a label (Mermaid 11.16 or later). The label is placed 10 px above its point.
    y_min, y_max = min(ticks), max(ticks)
    offset = 10 * (y_max - y_min) / (PLOT_HEIGHT - 10)
    tick_lines = [f"    line [{y}, {y}]" for y in ticks]
    tick_colors = [ZERO_COLOR if y == y_min else GRID_COLOR for y in ticks]
    for y, label in ticks.items():
        tick_lines.append(f'    line [{y - offset:.3f} "{_format_tick_label(label)}"]')
        tick_colors.append(TEXT_COLOR)

    config = {
        "xyChart": CHART_CONFIG,
        "themeVariables": {
            "xyChart": {
                "backgroundColor": "#00000000",
                "xAxisLabelColor": TEXT_COLOR,
                "xAxisTickColor": TEXT_COLOR,
                "yAxisLabelColor": "#00000000",
                "plotColorPalette": ", ".join(tick_colors + colors),
            }
        },
    }
    lines += [
        "```mermaid",
        "%%{init: " + json.dumps(config) + "}%%",
        "xychart-beta",
        f'    title "{scenario} / {name}"',
        f'    x-axis "iteration" {first_iteration} --> {max(first_iteration + 1, last_iteration)}',
        f'    y-axis "{y_label}" {y_min - offset:.3f} --> {y_max}',
        *tick_lines,
    ]
    for series_name, values in zip(names, transformed.T):
        # Two decimals are finer than one pixel and reduce the summary size.
        points = ",".join(f"{v:.2f}".rstrip("0").rstrip(".") for v in values)
        lines.append(f'    line "{series_name}" [{points}]')
    lines += ["```", ""]
    if len(errors) == 1:
        lines += ["Only one common iteration; see the raw NPZ records for its exact values.", ""]
    return lines + ["</details>"]


def _get_metadata(
    record: np.lib.npyio.NpzFile,
) -> tuple[str, tuple[str, ...], tuple[Measurement, ...]]:
    if "metadata" not in record.files:
        raise ValueError("Unsupported record schema; regenerate both records")
    metadata = json.loads(str(record["metadata"].item()))
    if metadata["version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported record schema; regenerate both records")
    algorithm = metadata["algorithm"]
    scenarios = tuple(metadata["scenarios"])
    # Older version-2 records may omit the label prefix.
    measurements = tuple(
        Measurement(item["name"], item["kind"], item.get("label_prefix", "dim"))
        for item in metadata["measurements"]
    )
    validate_names(algorithm, scenarios, measurements)
    if str(record["algorithm"].item()) != algorithm:
        raise ValueError("Inconsistent algorithm name in record")
    names = tuple(item.name for item in measurements)
    expected = {
        f"{scenario}/{name}"
        for scenario in scenarios
        for name in (*names, "stop_reason", "n_iterations")
    }
    if set(record.files) != expected | {"algorithm", "metadata"}:
        raise ValueError("Invalid record: missing or unexpected arrays")
    return algorithm, scenarios, measurements


def _get_termination(record: np.lib.npyio.NpzFile, scenario: str) -> tuple[int, str]:
    n_iterations = record[f"{scenario}/n_iterations"].item()
    stop_reason = record[f"{scenario}/stop_reason"].item()
    if type(n_iterations) is not int or n_iterations < 1:
        raise ValueError(f"{scenario}: invalid number of iterations")
    if stop_reason not in ("max_iterations", "should_stop"):
        raise ValueError(f"{scenario}: invalid stop reason")
    return n_iterations, stop_reason


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("pr")
    args = parser.parse_args()

    results: dict[str, dict[str, Comparison]] = {}
    stop_iterations: dict[str, tuple[int, int]] = {}
    stop_mismatch = False
    with (
        np.load(args.base, allow_pickle=False) as base,
        np.load(args.pr, allow_pickle=False) as pr,
    ):
        algorithm, scenarios, measurements = _get_metadata(base)
        if (algorithm, scenarios, measurements) != _get_metadata(pr):
            raise ValueError(
                "Both records must use the same algorithm, scenarios, and measurements"
            )
        names = tuple(item.name for item in measurements)
        for scenario in scenarios:
            n_base, base_stop = _get_termination(base, scenario)
            n_pr, pr_stop = _get_termination(pr, scenario)
            stop_iterations[scenario] = (n_base, n_pr)
            items = {}
            for item in measurements:
                name = item.name
                x_base = base[f"{scenario}/{name}"]
                x_pr = pr[f"{scenario}/{name}"]
                for array, n_iterations in ((x_base, n_base), (x_pr, n_pr)):
                    if array.ndim == 0 or len(array) != n_iterations + (item.first_iteration == 0):
                        raise ValueError(f"{scenario}/{name}: inconsistent record length")
                items[name] = _compare(x_base, x_pr, item)
            results[scenario] = items
            if base_stop != pr_stop or n_base != n_pr:
                stop_mismatch = True

    has_mismatch = any(
        result.first_mismatch is not None
        for items in results.values()
        for result in items.values()
    )
    outcome = "Non-equivalent" if stop_mismatch or has_mismatch else "Equivalent"
    lines = [f"### Equivalence check: {algorithm}", "", f"**Result: {outcome}**", ""]
    lines += _format_table(names, results, stop_iterations)
    lines += ["", "### Error charts", ""]
    for scenario, items in results.items():
        lines += [f"#### {scenario}", ""]
        for item in measurements:
            lines += _format_chart(scenario, item, items[item.name]) + [""]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
