"""Inspect retained PRISM predictions, graph annotations and paired comparisons."""

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from graphperturb.plot_style import WIDTH

METHODS = (
    ("drug_mean", "Fitting-line\ncompound mean", "reference"),
    ("static_shrunk", "Static R-GCN\nwith shrinkage", "proposed"),
    ("elastic_net_2000", "Per-drug\nelastic net", "control"),
)


def load_results(path: Path) -> dict:
    """Read existing PRISM diagnostics without loading predictions or fitting models.

    Args:
        path (Path): Published per-method summary JSON.

    Returns:
        dict: Saved diagnostics for every retained predictor.
    """
    saved = json.loads(path.read_text())
    for method, _, _ in METHODS:
        record = saved[method]
        if not math.isfinite(record["equal_drug_mse"]) or record["equal_drug_mse"] < 0:
            raise ValueError(f"Invalid MSE for {method}.")
        if not 0 <= record["mean_precision_at_20"] <= 1:
            raise ValueError(f"Invalid top-20 recovery for {method}.")
    return saved


def load_edges(path: Path) -> list[dict[str, str]]:
    """Read the published directed EGFR example annotations.

    Args:
        path (Path): CSV with source_symbol, target_symbol and relation columns.

    Returns:
        list[dict[str, str]]: Five retained biological relations.
    """
    with path.open(newline="") as stream:
        edges = list(csv.DictReader(stream))
    expected = {
        ("AURKA", "EGFR", "activation"),
        ("AP2M1", "EGFR", "inhibition"),
        ("PTPRG", "EGFR", "conflicting_effect"),
        ("EGFR", "DOCK1", "activation"),
        ("EGFR", "PRKDC", "activation"),
    }
    observed = {(row["source_symbol"], row["target_symbol"], row["relation"]) for row in edges}
    if len(edges) != 5 or observed != expected:
        raise ValueError("The example requires the five retained EGFR annotations.")
    return edges


def metric_table(saved: dict) -> pl.DataFrame:
    """Tabulate all saved methods under the original equal-drug evaluation.

    Args:
        saved (dict): Per-method published prediction diagnostics.

    Returns:
        DataFrame: MSE, concordance and top-20 recovery without reweighting.
    """
    return pl.DataFrame(
        [
            {
                "method": method,
                "equal_drug_mse": row["equal_drug_mse"],
                "within_drug_concordance": row["within_drug_pair_concordance"],
                "precision_at_20": row["mean_precision_at_20"],
            }
            for method, row in saved.items()
        ]
    )


def draw_node(
    axis: Axes,
    center: tuple[float, float],
    label: str,
    color: str,
    ink: str,
    *,
    bold: bool = False,
    width: float = 0.19,
) -> None:
    """Draw one rounded node in the graph's fixed coordinate system.

    Args:
        axis (Axes): Axis containing the graph example.
        center (tuple[float, float]): Horizontal and vertical node center.
        label (str): Node label.
        color (str): Outline and translucent fill color.
        ink (str): Text color for the active theme.
        bold (bool): Whether to emphasize the drug or annotated target.
        width (float): Node width in axis coordinates.

    Returns:
        None: Add the node and its label to the axis.
    """
    x, y = center
    axis.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - 0.047),
            width,
            0.094,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor=to_rgba(color, 0.13),
            edgecolor=to_rgba(color, 0.7),
            linewidth=0.75,
            zorder=3,
        )
    )
    axis.text(
        x,
        y,
        label,
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold" if bold else "normal",
        color=ink,
        zorder=4,
    )


def draw_graph(colors: dict[str, str], edges: list[dict[str, str]]) -> Figure:
    """Illustrate the saved biological annotations and the EGFR target readout.

    Args:
        colors (dict[str, str]): Semantic colors from the shared blog theme.
        edges (list[dict[str, str]]): Validated retained biological edge annotations.

    Returns:
        Figure: Compact, column-width graph example without a title or footnotes.
    """
    figure, axis = plt.subplots(figsize=(WIDTH, 4.45))
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    positions = {
        "AURKA": (0.15, 0.70),
        "AP2M1": (0.15, 0.51),
        "PTPRG": (0.15, 0.32),
        "EGFR": (0.50, 0.51),
        "DOCK1": (0.85, 0.64),
        "PRKDC": (0.85, 0.37),
    }
    relations = {
        "activation": (colors["control"], "-|>", "solid"),
        "inhibition": (colors["margin"], "-[", "solid"),
        "conflicting_effect": (colors["uncertainty"], "-|>", (0, (4, 2))),
    }
    for row in edges:
        source_x, source_y = positions[row["source_symbol"]]
        target_x, target_y = positions[row["target_symbol"]]
        if row["source_symbol"] == "AURKA":
            target_y += 0.038
        elif row["source_symbol"] == "PTPRG":
            target_y -= 0.038
        color, arrowstyle, linestyle = relations[row["relation"]]
        axis.add_patch(
            FancyArrowPatch(
                (source_x + 0.108, source_y),
                (target_x - 0.108, target_y),
                arrowstyle=arrowstyle,
                mutation_scale=9 if row["relation"] != "inhibition" else 6,
                linewidth=1.8,
                linestyle=linestyle,
                color=color,
                zorder=2,
            )
        )
    for label, center in positions.items():
        draw_node(
            axis,
            center,
            label,
            colors["control"] if label == "EGFR" else colors["reference"],
            colors["ink"],
            bold=label == "EGFR",
        )

    draw_node(axis, (0.50, 0.88), "Gefitinib", colors["accent"], colors["ink"], bold=True)
    axis.plot([0.50, 0.50], [0.82, 0.57], color=colors["accent"], linestyle=(0, (1.2, 2)), lw=1.6)
    axis.text(0.53, 0.76, "Annotated target", color=colors["accent"], va="center", fontsize=8)
    axis.text(0.15, 0.79, "Incoming edges", color=colors["muted"], ha="center", fontsize=8)
    axis.text(0.85, 0.79, "Outgoing edges", color=colors["muted"], ha="center", fontsize=8)

    axis.add_patch(
        FancyArrowPatch(
            (0.50, 0.45),
            (0.50, 0.24),
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.2,
            color=colors["ink"],
        )
    )
    axis.text(0.53, 0.34, "Updated EGFR state", color=colors["ink"], va="center", fontsize=8)
    draw_node(axis, (0.50, 0.18), "Target readout", colors["control"], colors["ink"], width=0.25)

    labels = ("Activation", "Inhibition", "Conflicting effect annotations")
    handles = [
        Line2D([0], [0], color=color, lw=1.8, linestyle=linestyle, label=label)
        for (color, _, linestyle), label in zip(relations.values(), labels, strict=True)
    ]
    axis.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncols=3,
        handlelength=2.5,
        columnspacing=1.9,
        fontsize=7,
    )
    return figure


def draw_results(colors: dict[str, str], results: dict[str, dict[str, float]]) -> Figure:
    """Compare saved prediction errors with descriptive top-20 drug recovery.

    Args:
        colors (dict[str, str]): Semantic colors from the shared blog theme.
        results (dict[str, dict[str, float]]): Saved metrics for the plotted predictors.

    Returns:
        Figure: Two aligned dot plots with explicit axes and direct numeric labels.
    """
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.35), sharey=True, layout="none")
    figure.subplots_adjust(left=0.22, right=0.985, bottom=0.26, top=0.90, wspace=0.28)
    for index, axis in enumerate(axes):
        axis.set_ylim(2.45, -0.55)
        axis.set_box_aspect(1 / 1.42)
        axis.set_yticks(range(3), [label for _, label, _ in METHODS])
        axis.tick_params(axis="y", length=0, pad=8, labelsize=8)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color(colors["muted"])
        axis.grid(axis="x", color=colors["rule"], linewidth=0.5)
        axis.text(-0.025, 1.06, "AB"[index], transform=axis.transAxes, fontweight="bold")
    axes[0].margins(x=0.25)
    axes[0].set_xlabel("Equal-drug MSE\n(lower is better)", labelpad=5)
    axes[1].set_xlim(0, 100)
    axes[1].set_xticks([0, 25, 50, 75, 100])
    axes[1].set_xlabel("Top-20 recovery (%)\n(higher is better)", labelpad=5)
    axes[1].tick_params(axis="y", labelleft=False)

    for row, (method, _, palette_key) in enumerate(METHODS):
        color = colors[palette_key]
        values = (
            results[method]["equal_drug_mse"],
            100 * results[method]["mean_precision_at_20"],
        )
        labels = (f"{values[0]:.4f}", f"{values[1]:.1f}%")
        for axis, value, label in zip(axes, values, labels, strict=True):
            axis.scatter(value, row, s=40, color=color, edgecolor="none", zorder=3)
            axis.annotate(
                label,
                xy=(value, row),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color=colors["ink"],
            )
    return figure


def draw_paired_contrasts(rows: list[dict], colors: dict[str, str]) -> Figure:
    """Plot saved paired MSE differences with their original intervals.

    Args:
        rows (list[dict]): Records with contrast, mse_difference, lower_95 and upper_95.
        colors (dict[str, str]): Shared semantic colours.

    Returns:
        Figure: Paired contrasts; negative values favour the first named predictor.
    """
    figure, axis = plt.subplots(figsize=(WIDTH, max(3, len(rows) * 0.42)))
    for index, row in enumerate(rows):
        lower, upper = float(row["lower_95"]), float(row["upper_95"])
        effect = float(row["mse_difference"])
        if not all(math.isfinite(value) for value in (lower, effect, upper)) or lower > upper:
            raise ValueError("Paired PRISM contrasts require finite ordered intervals.")
        axis.hlines(index, lower, upper, color=colors["proposed"])
        axis.plot(effect, index, "o", color=colors["proposed"])
    axis.axvline(0, color=colors["muted"], linestyle="--", linewidth=0.8)
    axis.set_yticks(range(len(rows)), [row["contrast"] for row in rows])
    axis.invert_yaxis()
    axis.set_xlabel("Paired MSE difference (first minus second)")
    return figure
