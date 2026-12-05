"""Describe saved control-reference and plate-transfer effects without refitting."""

import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import polars as pl

from graphperturb.plot_style import WIDTH


def load_results(path: Path) -> dict:
    """Read completed paired reports without opening cell-level expression.

    Args:
        path (Path): Saved evaluation summary.json.

    Returns:
        dict: Explicit control or transfer reports and design summaries.
    """
    result = json.loads(path.read_text())
    if not isinstance(result.get("paired_reports"), dict) or not result["paired_reports"]:
        raise ValueError("Expected nonempty paired control or plate-transfer reports.")
    return result


def effect_table(result: dict) -> pl.DataFrame:
    """Retain each fixed design's metric means and optimisation variation.

    Args:
        result (dict): Completed paired reports.

    Returns:
        DataFrame: One row per design, family, contrast and metric.
    """
    rows = []
    identities = set()
    for design, report in result["paired_reports"].items():
        for record in report["seed_summaries"]:
            identity = (design, record["family"], record["comparison"], record["metric"])
            if identity in identities:
                raise ValueError("Duplicate control or transfer contrast identity.")
            identities.add(identity)
            for key in ("mean", "sd"):
                value = record.get(key)
                if value is not None and (
                    type(value) not in (int, float) or not math.isfinite(value)
                ):
                    raise ValueError("Saved effect and optimisation spread must be finite or null.")
            values = record["values"]
            expected = record["expected_n"]
            if type(expected) is not int or expected < 1 or len(values) != expected:
                raise ValueError("Effects must retain every declared optimisation repeat.")
            if any(
                value is not None and (type(value) not in (int, float) or not math.isfinite(value))
                for value in values
            ):
                raise ValueError("Optimisation values must be finite or explicitly undefined.")
            defined = sum(value is not None for value in values)
            if record["n"] != defined:
                raise ValueError("Defined optimisation counts disagree with the saved values.")
            expected_mean = mean(values) if defined == expected else None
            expected_sd = stdev(values) if defined == expected and expected > 1 else None
            for key, expected_value in (("mean", expected_mean), ("sd", expected_sd)):
                value = record[key]
                if (value is None) != (expected_value is None) or (
                    value is not None
                    and not math.isclose(value, expected_value, rel_tol=1e-9, abs_tol=1e-12)
                ):
                    raise ValueError("Saved effect differs from its complete optimisation support.")
            rows.append({"design": design, **record})
    if not rows:
        raise ValueError("The paired reports contain no declared metric contrasts.")
    return pl.DataFrame(rows)


def draw_effects(table: pl.DataFrame, metric: str, colors: dict):
    """Plot fixed-design effects without interpreting optimiser repeats as biological trials.

    Args:
        table (DataFrame): Validated saved effects and their optimisation variation.
        metric (str): Explicit metric to display.
        colors (dict): Shared semantic palette.

    Returns:
        Figure: Effect means with undefined entries retained as labelled rows.
    """
    rows = table.filter(pl.col("metric") == metric).to_dicts()
    if not rows:
        raise ValueError(f"No saved control or transfer effects for {metric!r}.")
    figure, axis = plt.subplots(figsize=(WIDTH, max(3.2, 0.55 * len(rows))))
    labels = []
    multiple_designs = len({row["design"] for row in rows}) > 1
    for position, row in enumerate(rows):
        comparison = (
            row["comparison"]
            .replace("state_present_targets_present", "state + targets")
            .replace("state_absent_targets_absent", "no state or targets")
            .replace("target_minus_source", "target − source")
            .replace("_", " ")
        )
        label = f"{row['family'].replace('_', ' ')}: {comparison}"
        labels.append(f"{row['design']}\n{label}" if multiple_designs else label)
        if row["mean"] is None:
            axis.text(0.98, position, "undefined", ha="right", transform=axis.get_yaxis_transform())
        else:
            for index, value in enumerate(row["values"]):
                offset = (index - (len(row["values"]) - 1) / 2) * 0.12
                axis.plot(value, position + offset, ".", color=colors["muted"], markersize=3)
            axis.plot(row["mean"], position, "o", color=colors["accent"])
    axis.axvline(0, color=colors["muted"], linewidth=0.8)
    axis.set(yticks=range(len(rows)), yticklabels=labels, xlabel=f"Saved paired {metric} effect")
    axis.invert_yaxis()
    axis.grid(axis="x")
    return figure


def load_published_plate_results(path: Path) -> pl.DataFrame:
    """Read fixed plate directions from the retained numerical companion.

    Args:
        path (Path): Published extension numerical companion.

    Returns:
        DataFrame: Validated saved directional effects and optimizer spread.
    """
    saved = json.loads(path.read_text())
    if saved.get("schema_version") != "extension_numerical_companion_1":
        raise ValueError("Expected the published extension numerical companion.")
    reports = saved["results"]["branches"]["plate"]["contrasts"]
    paired = {row["report_id"]: {"seed_summaries": row["contrasts"]} for row in reports}
    if len(paired) != len(reports):
        raise ValueError("Plate-direction identifiers must be unique.")
    return effect_table({"paired_reports": paired})
