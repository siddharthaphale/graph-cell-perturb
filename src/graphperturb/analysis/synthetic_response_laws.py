"""Analyse graph predictors under controlled response-generating laws."""

import json
import math
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from graphperturb.metrics.synthetic_systems import paired_t_interval
from graphperturb.plot_style import PALETTE, PANEL_ASPECT, WIDTH, panel_letter


def validate_results(summaries: dict) -> None:
    """Require every fixed law and predictor with eight finite system-level errors.

    Args:
        summaries (dict): Saved normalized-error summaries by law and predictor.

    Returns:
        None: Raise if support, interval ordering or mean consistency is invalid.
    """
    if set(summaries) != set(LAWS):
        raise ValueError("Synthetic figures require all three response laws.")
    for law, records in summaries.items():
        if set(records) != {name for name, _, _ in MODELS}:
            raise ValueError(f"{law}: every fixed predictor must appear exactly once.")
        for record in records.values():
            values = record["values"]
            if len(values) != SYSTEMS:
                raise ValueError("Intervals must summarize eight independent systems.")
            if any(
                type(value) not in (int, float) or not math.isfinite(value)
                for value in [*values, record["mean"], record["lower"], record["upper"]]
            ):
                raise ValueError("Normalized errors and interval endpoints must be finite.")
            if any(value < 0 for value in values):
                raise ValueError("Normalized RMSE cannot be negative.")
            if not record["lower"] <= record["mean"] <= record["upper"]:
                raise ValueError("The saved interval must enclose its mean.")
            if not math.isclose(mean(values), record["mean"], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError("Saved mean differs from the eight system errors.")


LAWS = ("neighbour", "interaction", "local")


MODELS = (
    ("correct_graph", "Correct graph", "blue"),
    ("rewired_graph", "Rewired graph", "green"),
    ("nodewise_graph", "Nodewise graph", "orange"),
    ("target_local_mlp", "Target-local MLP", "sky"),
    ("graph_summary_mlp", "Graph-summary MLP", "purple"),
    ("target_conditioned_mlp", "Target-conditioned\nMLP", "red"),
)


SYSTEMS, SEEDS, CONFIDENCE = 8, 2, 0.95


LEFT, PANEL_WIDTH, TOP, GAP, BOTTOM = 1.65, 4.0, 0.28, 0.62, 0.88


def draw_law(
    ax: Axes,
    summaries: dict[str, dict],
    colors: dict[str, str],
    palette: dict[str, str],
    limits: tuple[float, float],
) -> None:
    """Draw every model's system means and descriptive interval for one law.

    Args:
        ax (Axes): Panel to populate.
        summaries (dict[str, dict]): Normalized-error summaries by arm.
        colors (dict[str, str]): Shared theme colors.
        palette (dict[str, str]): Shared model palette.
        limits (tuple[float, float]): Common horizontal limits across all laws.

    Returns:
        None: Populate the panel without a title.
    """
    ax.axvline(1, color=colors["muted"], linestyle=":", linewidth=1, zorder=1)
    for row, (arm, _, color_name) in enumerate(MODELS):
        record = summaries[arm]
        color = palette[color_name]
        ax.plot(
            [record["lower"], record["upper"]],
            [row, row],
            color=color,
            linewidth=1.8,
            solid_capstyle="butt",
            zorder=3,
        )
        ax.plot(
            record["mean"],
            row,
            marker="o",
            markersize=6,
            markerfacecolor=color,
            markeredgecolor=colors["surface"],
            markeredgewidth=0.8,
            linestyle="none",
            zorder=4,
        )
        ax.plot(
            record["values"],
            [row + 0.23] * SYSTEMS,
            marker="o",
            markersize=3,
            markerfacecolor=color,
            markeredgewidth=0,
            alpha=0.7,
            linestyle="none",
            zorder=2,
        )
    ax.set_yticks(range(len(MODELS)), [label for _, label, _ in MODELS])
    ax.set_ylim(len(MODELS) - 0.38, -0.5)
    ax.set_xlim(*limits)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=colors["rule"], linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Held RMSE ÷ training-mean RMSE")


def draw_figure(summaries: dict[str, dict[str, dict]], colors: dict[str, str]) -> Figure:
    """Draw the three response laws with identical model order and horizontal scale.

    Args:
        summaries (dict[str, dict[str, dict]]): Normalized summaries by law and model.
        colors (dict[str, str]): Shared theme colors.

    Returns:
        Figure: Three vertically stacked panels, ready for export.
    """
    palette = PALETTE
    lower, upper = 0.0, 1.0
    for records in summaries.values():
        for record in records.values():
            lower = min(lower, record["lower"], *record["values"])
            upper = max(upper, record["upper"], *record["values"])
    margin = 0.035 * (upper - lower)
    limits = (lower - margin, upper + margin)
    width = plt.rcParams["figure.figsize"][0]
    panel_height = PANEL_WIDTH / PANEL_ASPECT
    height = TOP + len(LAWS) * panel_height + (len(LAWS) - 1) * GAP + BOTTOM
    fig = plt.figure(figsize=(width, height), layout="none")
    for index, (law, letter) in enumerate(zip(LAWS, "ABC", strict=True)):
        bottom = BOTTOM + (len(LAWS) - 1 - index) * (panel_height + GAP)
        ax = fig.add_axes(
            (LEFT / width, bottom / height, PANEL_WIDTH / width, panel_height / height)
        )
        draw_law(ax, summaries[law], colors, palette, limits)
        panel_letter(ax, letter, colors)
    # Display exact local-response percentages without changing the common scale.
    for row, (model, _, _) in enumerate(MODELS):
        record = summaries["local"][model]
        label = (
            f"{100 * record['mean']:.2f}% "
            f"[{100 * record['lower']:.2f}, {100 * record['upper']:.2f}]"
        )
        fig.axes[2].text(0.18, row, label, color=colors["ink"], va="center", fontsize=8)
    fig.legend(
        [
            Line2D([], [], color=colors["ink"], marker="o", markersize=6, linewidth=1.8),
            Line2D([], [], color=colors["ink"], marker="o", markersize=3, linestyle="none"),
            Line2D([], [], color=colors["muted"], linestyle=":", linewidth=1),
        ],
        ["Mean and 95% CI", "System mean", "Training mean"],
        ncol=3,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.008),
        handlelength=1.7,
        columnspacing=1.4,
        labelcolor=colors["ink"],
    )
    return fig


def summarize_scores(path: Path) -> dict[str, dict[str, dict]]:
    """Validate the complete saved matrix and summarize normalized system means.

    Args:
        path (Path): Follow-up evaluation's saved ``scores.json`` file.

    Returns:
        dict[str, dict[str, dict]]: Descriptive normalized-error summaries by law and arm.
    """
    rows = json.loads(path.read_text())["rows"]
    if not isinstance(rows, list) or len(rows) != SYSTEMS * SEEDS * len(LAWS) * len(MODELS):
        raise ValueError("Expected all 288 rows: eight systems, two seeds, three laws, six arms.")
    arms = {arm for arm, _, _ in MODELS}
    values, references = {}, {}
    systems, seeds = set(), set()
    for row in rows:
        law, arm, system, seed = (row[key] for key in ("law", "arm", "system", "seed"))
        if law not in LAWS or arm not in arms:
            raise ValueError(f"Unexpected response law or model: {law!r}, {arm!r}.")
        if type(system) is not int or type(seed) is not int or system < 0 or seed < 0:
            raise ValueError("System and seed identifiers must be nonnegative integers.")
        key = (law, arm, system, seed)
        if key in values:
            raise ValueError(f"Duplicate score row: {key}.")
        error, reference = row["rmse"], row["reference"]
        if any(type(value) not in (float, int) for value in (error, reference)):
            raise ValueError(f"Score values must be numeric: {key}.")
        if not np.isfinite([error, reference]).all() or error < 0 or reference <= 0:
            raise ValueError(
                f"Scores need finite nonnegative errors and positive references: {key}."
            )
        condition = (law, system)
        if condition in references and reference != references[condition]:
            raise ValueError(f"Training-mean reference differs across arms or seeds: {condition}.")
        references[condition] = reference
        values[key] = error / reference
        systems.add(system)
        seeds.add(seed)
    if len(systems) != SYSTEMS or len(seeds) != SEEDS:
        raise ValueError("Expected exactly eight independent systems and two optimizer seeds.")
    expected = {
        (law, arm, system, seed)
        for law in LAWS
        for arm in arms
        for system in systems
        for seed in seeds
    }
    if set(values) != expected:
        raise ValueError("The saved matrix is missing model, law, system or seed combinations.")
    summaries = {
        law: {
            arm: paired_t_interval(
                [
                    float(np.mean([values[(law, arm, system, seed)] for seed in sorted(seeds)]))
                    for system in sorted(systems)
                ],
                CONFIDENCE,
            )
            for arm, _, _ in MODELS
        }
        for law in LAWS
    }
    for records in summaries.values():
        for record in records.values():
            record["values"] = record.pop("differences")
    return summaries


HISTORICAL_METHODS = (
    ("correct", "Correct graph", "proposed"),
    ("nodewise", "Nodewise", "control"),
    ("rewired", "Rewired (mean of 3)", "control"),
    ("dense", "Dense MLP", "reference"),
    ("ridge_raw", "Ridge", "reference"),
    ("ridge_interactions", "Ridge + interactions", "reference"),
)


def load_fixed_network_results(path: Path) -> tuple[list[dict], float]:
    """Read the original fixed-network experiment independently of the follow-up.

    Args:
        path (Path): Retained diagnostic companion or its exact diagnostics projection.

    Returns:
        tuple[list[dict], float]: Two mechanism panels and saved companion accuracy target.
    """
    diagnostics = json.loads(path.read_text())["diagnostics"]
    design = diagnostics["design"]
    results = diagnostics["initial"]["results"]
    by_mechanism = {row["mechanism"]: row for row in results}
    if len(results) != 2 or set(by_mechanism) != {"positive", "negative"}:
        raise ValueError("Both completed synthetic mechanisms are required.")
    if design["steps"] != 1500 or design["sizes"]["test"] != 1024:
        raise ValueError("Saved design differs from the figure's stated fitting and test scope.")
    panels = []
    for mechanism in ("positive", "negative"):
        result = by_mechanism[mechanism]
        neural = result["neural_arms"]
        for row in neural.values():
            if len(row["values"]) != 3 or not all(math.isfinite(v) for v in row["values"]):
                raise ValueError("Each neural arm must retain three finite optimizer scores.")
            if not math.isclose(mean(row["values"]), row["mean"], abs_tol=1e-12):
                raise ValueError("Saved neural mean differs from individual scores.")
        rewired = [
            mean(values)
            for values in zip(*(neural[f"rewire_{i}"]["values"] for i in range(1, 4)), strict=True)
        ]
        panel = {}
        for arm, _, _ in HISTORICAL_METHODS:
            if arm == "rewired":
                values = rewired
            elif arm in neural:
                values = neural[arm]["values"]
            else:
                values = [result["references"][arm]]
            if not all(math.isfinite(v) and v >= 0 for v in values):
                raise ValueError("All plotted RMSEs must be finite and nonnegative.")
            panel[arm] = values
        panels.append(panel)
    target = diagnostics["longer_fitting"]["accuracy_target_rmse"]
    if not math.isclose(target, 0.1 * by_mechanism["negative"]["references"]["mean"]):
        raise ValueError("The companion target must remain 10% of its training-mean RMSE.")
    return panels, target


def draw_fixed_network(panels: list[dict], target: float, colors: dict[str, str]):
    """Compare mechanisms with shared axes and descriptive optimizer points.

    Args:
        panels (list[dict]): Saved scores for the edge-dependent and companion mechanisms.
        target (float): Specified accuracy target for the companion mechanism.
        colors (dict[str, str]): Shared semantic palette for the active theme.

    Returns:
        Figure: Two panels with seed points, means and deterministic ridge references.
    """
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.35), sharey=True, layout="none")
    figure.subplots_adjust(left=0.245, right=0.985, bottom=0.23, top=0.92, wspace=0.10)
    for axis, panel, letter in zip(axes, panels, "AB", strict=True):
        for y, (arm, _, color_key) in enumerate(HISTORICAL_METHODS):
            values = panel[arm]
            color = colors[color_key]
            if len(values) == 3:
                axis.scatter(
                    values,
                    y + np.linspace(-0.16, 0.16, 3),
                    s=10,
                    color=color,
                    alpha=0.7,
                    linewidths=0,
                    zorder=3,
                )
                axis.plot(
                    mean(values), y, "|", color=color, markersize=9, markeredgewidth=1.4, zorder=4
                )
            else:
                axis.plot(values[0], y, "D", color=color, markersize=3.5, zorder=3)
        axis.set_xlim(0, 0.49)
        axis.set_xticks((0, 0.2, 0.4))
        axis.set_ylim(len(HISTORICAL_METHODS) - 0.5, -0.5)
        axis.set_yticks(
            range(len(HISTORICAL_METHODS)), [label for _, label, _ in HISTORICAL_METHODS]
        )
        axis.set_xlabel("Held-input RMSE")
        axis.set_title(letter, loc="left")
        axis.tick_params(axis="y", length=0, labelsize=8, pad=7)
        axis.grid(axis="x", alpha=0.5)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
    axes[1].axvline(target, color=colors["margin"], linestyle="--", linewidth=1, zorder=2)
    return figure
