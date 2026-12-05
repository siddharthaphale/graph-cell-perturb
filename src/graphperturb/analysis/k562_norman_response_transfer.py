"""Analyse saved K562 and Norman perturbation-transfer evidence."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from graphperturb.plot_style import PANEL_ASPECT, WIDTH, panel_letter


METHODS = (
    ("training_mean", "Training mean", "reference"),
    ("ridge", "Ridge (GenePT)", "reference"),
    ("mlp", "MLP (GenePT; 3 seeds)", "reference"),
    ("genept_retrieval", "GenePT retrieval", "reference"),
    ("graph_retrieval", "Biological graph retrieval", "graph"),
    ("rewired_retrieval", "Rewired retrieval (5 graphs)", "control"),
    ("adapert", "AdaPert (3 checkpoints)", "released"),
)


METHOD_NAMES = {method: name for method, name, _ in METHODS}


CONTRASTS = (
    ("adapert_vs_strongest_nongraph", "released"),
    ("graph_vs_rewired_mean", "graph"),
    ("graph_vs_genept_retrieval", "graph"),
)


FAVOURING_ORIENTATION = {"rmse": "second minus first", "discrimination": "first minus second"}


def panel_pair(
    left: float, bottom: float, top: float = 0.24, right: float = 0.1, gap: float = 0.3
) -> tuple[Figure, list[Axes]]:
    """Create two side-by-side panels with a shared row axis and fixed panel aspect.

    Args:
        left (float): Left margin for row labels, in inches.
        bottom (float): Bottom margin for axis labels and legends, in inches.
        top (float): Top margin for panel letters, in inches.
        right (float): Right margin, in inches.
        gap (float): Horizontal gap between panels, in inches.

    Returns:
        tuple[Figure, list[Axes]]: Figure and its two panels.
    """
    width = plt.rcParams["figure.figsize"][0]
    panel_width = (width - left - right - gap) / 2
    height = bottom + panel_width / PANEL_ASPECT + top
    fig, axes = plt.subplots(1, 2, figsize=(width, height), sharey=True, layout="none")
    fig.subplots_adjust(
        left=left / width,
        right=1 - right / width,
        bottom=bottom / height,
        top=1 - top / height,
        wspace=gap / panel_width,
    )
    return fig, list(axes)


def style_rows(ax: Axes, labels: list[str], colors: dict[str, str]) -> None:
    """Lay out labelled method or contrast rows with a recessive vertical grid.

    Args:
        ax (Axes): Panel holding one row per labelled entry.
        labels (list[str]): Row labels from top to bottom.
        colors (dict[str, str]): Theme colours.

    Returns:
        None: Format the panel in place.
    """
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.45, -0.6)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=colors["rule"], linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def legend_row(
    fig: Figure, handles: list[Line2D], labels: list[str], height: float, colors: dict[str, str]
) -> None:
    """Add one centred legend row below both panels.

    Args:
        fig (Figure): Figure receiving the legend.
        handles (list[Line2D]): Legend glyphs.
        labels (list[str]): Legend text in glyph order.
        height (float): Distance of the row's base above the figure bottom, in inches.
        colors (dict[str, str]): Theme colours.

    Returns:
        None: Add the legend row.
    """
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, height / fig.get_figheight()),
        ncol=len(handles),
        frameon=False,
        handlelength=1.6,
        columnspacing=1.2,
        handletextpad=0.5,
        labelcolor=colors["ink"],
    )


def contrast_label(contrast: dict, strongest: str) -> str:
    """Name the two arms of a primary contrast for a row label.

    Args:
        contrast (dict): Saved primary contrast with ``first`` and ``second`` arms.
        strongest (str): Strongest validation-selected nongraph reference.

    Returns:
        str: Multi-line row label naming the first and second methods.
    """
    names = {
        "adapert": "AdaPert",
        "graph_retrieval": "Biological graph retrieval",
        "rewired_retrieval": "vs rewired retrieval\n(mean of 5)",
        "genept_retrieval": "vs GenePT retrieval",
        "strongest_nongraph_reference": f"vs strongest nongraph\n({METHOD_NAMES[strongest]})",
    }
    return f"{names[contrast['first']]}\n{names[contrast['second']]}"


def draw_primary_contrasts(colors: dict[str, str], summary: dict, strongest: str) -> Figure:
    """Draw the three primary paired contrasts for RMSE and discrimination.

    Args:
        colors (dict[str, str]): Theme and role colours.
        summary (dict): Saved bootstrap summary with primary contrasts.
        strongest (str): Strongest validation-selected nongraph reference.

    Returns:
        Figure: RMSE-contrast and discrimination-contrast panels sharing contrast rows.
    """
    fig, axes = panel_pair(left=1.5, bottom=0.86)
    panels = (
        (
            "rmse",
            "RMSE reduction (second − first)\n> 0 favours the first-named method",
            "{x:.3f}",
        ),
        (
            "discrimination",
            "Discrimination gain (first − second)\n> 0 favours first; 95% unadjusted",
            "{x:.1f}",
        ),
    )
    for ax, (metric, xlabel, tick_format) in zip(axes, panels, strict=True):
        ax.axvline(0, color=colors["muted"], linewidth=0.9, zorder=1)
        for row, (key, role) in enumerate(CONTRASTS):
            saved = summary["primary_contrasts"][key]["metrics"][metric]
            if saved["orientation"] != FAVOURING_ORIENTATION[metric]:
                raise ValueError(f"{key} {metric} is not oriented to favour the first method.")
            intervals = saved["intervals"]
            color = colors[role]
            if "bonferroni" in intervals:
                ax.plot(
                    intervals["bonferroni"],
                    [row, row],
                    color=color,
                    linewidth=1.0,
                    solid_capstyle="butt",
                    zorder=2,
                )
            ax.plot(
                intervals["pointwise"],
                [row, row],
                color=color,
                linewidth=5.0,
                solid_capstyle="butt",
                zorder=2,
            )
            ax.plot(
                saved["effect"],
                row,
                marker="o",
                markersize=5.5,
                markerfacecolor=colors["surface"],
                markeredgecolor=color,
                markeredgewidth=1.3,
                linestyle="none",
                zorder=3,
            )
        ax.set_xlabel(xlabel)
        ax.xaxis.set_major_formatter(tick_format)
    for axis in axes:
        axis.margins(x=0.1)
    labels = [contrast_label(summary["primary_contrasts"][key], strongest) for key, _ in CONTRASTS]
    style_rows(axes[0], labels, colors)
    axes[1].tick_params(axis="y", length=0)
    axes[1].spines["left"].set_visible(False)
    for ax, letter in zip(axes, "AB", strict=True):
        panel_letter(ax, letter, colors)
    adjusted = summary["bootstrap"]["bonferroni_level"]
    count = summary["settings"]["primary_contrast_count"]
    legend_row(
        fig,
        [
            Line2D(
                [],
                [],
                color=colors["ink"],
                marker="o",
                markersize=5.5,
                markerfacecolor=colors["surface"],
                linestyle="none",
            ),
            Line2D([], [], color=colors["ink"], linewidth=5.0, solid_capstyle="butt"),
            Line2D([], [], color=colors["ink"], linewidth=1.0),
        ],
        [
            "Paired mean difference",
            f"{summary['bootstrap']['pointwise_level']:.0%} pointwise interval",
            f"{adjusted:.1%} Bonferroni interval ({count} contrasts)",
        ],
        0.02,
        colors,
    )
    return fig


def load_neighbor_results(source: Path) -> tuple[dict, list[dict[str, str]]]:
    """Check saved K562 summaries against the query rows used in the figure.

    Args:
        source (Path): Compact figure-data JSON or completed diagnostic directory.

    Returns:
        tuple[dict, list[dict[str, str]]]: Verified summary and query records.
    """
    if source.is_dir():
        status = json.loads((source / "status.json").read_text())["status"]
        summary = json.loads((source / "summary.json").read_text())
        with (source / "per_perturbation_diagnostics.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        saved = json.loads(source.read_text())
        if saved["schema_version"] != "k562_neighbor_figure_1":
            raise ValueError("Unknown compact response-transfer figure schema.")
        status, summary, rows = saved["status"], saved["summary"], saved["queries"]
    if status != "complete":
        raise ValueError("Plotting requires a completed diagnostic artifact.")
    settings = summary["settings"]
    if settings["focal_method"] != "graph_retrieval":
        raise ValueError("This figure labels biological graph retrieval as the focal method.")
    if len(rows) != summary["query_count"] or len({row["gene"] for row in rows}) != len(rows):
        raise ValueError("Saved query count or unique identities disagree with the CSV.")
    bins = summary["coverage_bins"]["training_neighbors_1hop"]
    if set(row["coverage_bin_1hop"] for row in rows) - bins.keys():
        raise ValueError("Query coverage bins are absent from the saved summary.")
    for label, outcomes in bins.items():
        values = np.asarray(
            [
                float(row["gain_vs_genept_retrieval"])
                for row in rows
                if row["coverage_bin_1hop"] == label
            ]
        )
        record = outcomes["gain_vs_genept_retrieval"]
        if record["n"] != values.size or record["undefined"] != 0 or not np.isfinite(values).all():
            raise ValueError(f"Invalid saved count or undefined gain for coverage bin {label}.")
        if values.size:
            bounds = np.asarray(record["interval"], dtype=float)
            if (
                not np.isclose(values.mean(), record["mean"], rtol=1e-10, atol=1e-12)
                or bounds.shape != (2,)
                or not np.isfinite(bounds).all()
                or bounds[0] > bounds[1]
            ):
                raise ValueError(f"Saved means or interval endpoints disagree in bin {label}.")
        elif record["mean"] is not None or record["interval"] != [None, None]:
            raise ValueError(f"Empty coverage bin {label} must have undefined summary values.")
    for row in rows:
        neighbors = int(row["training_neighbors_1hop"])
        dispersion = row["response_dispersion_1hop"]
        if (neighbors < 2) != (dispersion == ""):
            raise ValueError("Response dispersion must be undefined below two training neighbours.")
        if dispersion and (not np.isfinite(float(dispersion)) or float(dispersion) < 0):
            raise ValueError("Defined response dispersion must be finite and nonnegative.")
        if (
            not np.isfinite(float(row["rmse_graph_retrieval"]))
            or float(row["rmse_graph_retrieval"]) < 0
        ):
            raise ValueError("Saved biological-retrieval RMSE must be finite and nonnegative.")
    return summary, rows


def draw_neighbors(
    summary: dict, rows: list[dict[str, str]], colors: dict, width: float = WIDTH
):
    """Draw coverage-binned gain and training-neighbour disagreement versus error.

    Args:
        summary (dict): Verified saved means and paired bootstrap intervals.
        rows (list[dict[str, str]]): Verified per-perturbation CSV records.
        colors (dict): Semantic colors from the shared blog theme.
        width (float): Shared figure width in inches.

    Returns:
        Figure: Two-panel figure without a canvas title or footnote.
    """
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(width, 2.9), layout="constrained")
    bins = summary["coverage_bins"]["training_neighbors_1hop"]
    for index, outcomes in enumerate(bins.values()):
        record = outcomes["gain_vs_genept_retrieval"]
        if record["n"]:
            axes[0].vlines(
                index,
                *np.asarray(record["interval"]) * 1000,
                color=colors["proposed"],
                linewidth=1.7,
            )
            axes[0].plot(index, record["mean"] * 1000, "o", color=colors["proposed"], markersize=5)
    labels = [
        f"{label.replace('-', '–')}\n(n={outcomes['gain_vs_genept_retrieval']['n']})"
        for label, outcomes in bins.items()
    ]
    axes[0].set_xticks(range(len(labels)), labels)
    axes[0].set_xlim(-0.5, len(labels) - 0.5)
    axes[0].axhline(0, color=colors["muted"], linestyle="--", linewidth=0.8, zorder=0)
    axes[0].set_xlabel("One-hop training neighbours")
    axes[0].set_ylabel("RMSE gain over GenePT (×10⁻³)")
    defined = [row for row in rows if row["response_dispersion_1hop"] != ""]
    axes[1].scatter(
        [float(row["response_dispersion_1hop"]) for row in defined],
        [float(row["rmse_graph_retrieval"]) for row in defined],
        s=13,
        color=colors["proposed"],
        alpha=0.55,
        edgecolors="none",
    )
    axes[1].set_xlabel("Training-neighbour response dispersion")
    axes[1].set_ylabel("Biological-retrieval RMSE")
    for axis, letter in zip(axes, "AB", strict=True):
        axis.set_box_aspect(1 / PANEL_ASPECT)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.5, zorder=0)
        axis.text(-0.14, 1.05, letter, transform=axis.transAxes, weight="bold", fontsize=10)
    return figure



def load_k562_results(path: Path) -> dict:
    """Read the published K562 summary or a compatible saved scoring summary.

    Args:
        path (Path): Published graph-evidence bundle or K562 score summary.

    Returns:
        dict: Saved methods, paired contrasts and inference settings.
    """
    saved = json.loads(path.read_text())
    summary = saved["k562"]["summary"] if "k562" in saved else saved
    if not {"methods", "primary_contrasts", "bootstrap", "settings"}.issubset(summary):
        raise ValueError("Expected complete K562 methods and primary contrasts.")
    method_table(summary["methods"])
    return summary


def load_norman_results(path: Path) -> dict:
    """Read inspected Norman development results without accessing expression.

    Args:
        path (Path): Published Norman response summary.

    Returns:
        dict: Saved development metrics, training-only selections and coverage.
    """
    saved = json.loads(path.read_text())
    if saved.get("test_expression_accessed") is not False:
        raise ValueError("The published Norman analysis must leave test expression unopened.")
    if saved.get("evaluation_scope") != "inspected development validation":
        raise ValueError("Norman results must retain their inspected development scope.")
    method_table(saved["metrics"])
    return saved


def method_table(methods: dict) -> pl.DataFrame:
    """Tabulate existing metric estimates without pooling datasets or rerunning inference.

    Args:
        methods (dict): Method to metric to saved mean and interval mapping.

    Returns:
        DataFrame: Long-form saved estimates including their exact interval bounds.
    """
    rows = []
    for method, metrics in methods.items():
        for metric, record in metrics.items():
            bounds = record["interval"]
            values = [record["mean"], *bounds]
            if len(bounds) != 2 or not np.isfinite(values).all() or bounds[0] > bounds[1]:
                raise ValueError(f"Invalid saved interval for {method}/{metric}.")
            rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "mean": record["mean"],
                    "lower": bounds[0],
                    "upper": bounds[1],
                }
            )
    if not rows:
        raise ValueError("Saved method metrics cannot be empty.")
    return pl.DataFrame(rows)


def draw_method_results(methods: dict, colors: dict[str, str]) -> Figure:
    """Show absolute RMSE and discrimination for one dataset only.

    Args:
        methods (dict): Validated saved per-method metrics.
        colors (dict[str, str]): Shared semantic colours.

    Returns:
        Figure: Two panels with unchanged saved pointwise intervals.
    """
    table = method_table(methods)
    names = list(methods)
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, max(3.2, len(names) * 0.35)), sharey=True)
    for axis, metric in zip(axes, ("rmse", "discrimination"), strict=True):
        rows = {row["method"]: row for row in table.filter(pl.col("metric") == metric).to_dicts()}
        for index, name in enumerate(names):
            row = rows[name]
            color = colors["graph"] if name == "graph_retrieval" else colors["reference"]
            axis.hlines(index, row["lower"], row["upper"], color=color)
            axis.plot(row["mean"], index, "o", color=color)
        axis.set_xlabel("Response RMSE" if metric == "rmse" else "Perturbation discrimination")
        axis.margins(x=0.08)
    axes[0].set_yticks(
        range(len(names)), [METHOD_NAMES.get(name, name.replace("_", " ")) for name in names]
    )
    axes[0].invert_yaxis()
    return figure
