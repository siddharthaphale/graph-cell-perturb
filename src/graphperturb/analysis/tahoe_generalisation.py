"""Analyse repeated unseen-drug and unseen-cell-line comparisons."""

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from graphperturb.plot_style import PANEL_ASPECT, WIDTH

CONTRAST_LABELS = {
    "ridge_annotation_increment": "Ridge: add annot.",
    "mlp_annotation_increment": "MLP: add annot.",
    "graph_vs_nodewise": "Graph vs nodewise",
    "graph_vs_rewired": "Graph vs rewired",
}


def load_results(path: Path) -> dict:
    """Validate complete repetition summaries without recomputing their intervals.

    Args:
        path (Path): Saved summary with both transfer tasks and all eligible models.

    Returns:
        dict: Validated plotting values, preserving undefined estimates.
    """
    source = json.loads(path.read_text())
    if source.get("schema_version") != "mean_response_repetitions_1":
        raise ValueError("Expected the repeated mean-response summary schema.")
    if source.get("complete") is not True or set(source["tasks"]) != set(TASKS):
        raise ValueError("Figures require a complete report with both transfer tasks.")
    repetitions = len(source["repetition_ids"])
    if repetitions < 1 or len(set(source["repetition_ids"])) != repetitions:
        raise ValueError("Figures require distinct nonempty repetition identities.")
    interval = source["interval"]
    if (
        not 0 < interval["level"] < 1
        or interval["pointwise"] is not True
        or interval["degrees_of_freedom"] != (repetitions - 1 if repetitions > 1 else None)
        or interval["biological_generalization"] is not False
    ):
        raise ValueError("Figures require conditional pointwise repetition summaries.")
    for task, panel in source["tasks"].items():
        expected = set(METHOD_LABELS) - ({"known_drug"} if task == "unseen_compound" else set())
        if set(panel["overview"]) != expected or set(panel["specificity"]) != expected:
            raise ValueError(f"{task}: every eligible model must appear exactly once.")
        if panel["candidate_count"] != (5 if task == "unseen_compound" else 24):
            raise ValueError("Retrieval candidate counts disagree with the fixed design.")
        estimates = [
            entry[metric]
            for entry in panel["overview"].values()
            for metric in ("rmse", "pearson", "mrr", "rmse_improvement")
        ]
        estimates += [panel["contrasts"][name] for name in CONTRAST_LABELS]
        estimates += [*panel["specificity"].values(), panel["empirical_specificity"]]
        for estimate in estimates:
            _validate_estimate(estimate, repetitions)
        null = panel["overview"]["no_change"]["mrr"]["mean"]
        shared = panel["overview"]["shared_shift"]["mrr"]["mean"]
        if not _finite(null) or not math.isclose(null, shared, abs_tol=1e-12):
            raise ValueError("The compound-agnostic MRR references must agree.")
    return {"preview": False, "tasks": source["tasks"]}


TASKS = ("unseen_compound", "unseen_line")


METHOD_LABELS = {
    "no_change": "No change",
    "shared_shift": "Shared shift",
    "known_drug": "Known-drug",
    "ridge": "Ridge",
    "ridge_annotations": "Ridge + annot.",
    "mlp": "MLP",
    "mlp_annotations": "MLP + annot.",
    "graph": "Biological graph",
    "nodewise": "Nodewise",
    "rewired": "Rewired",
}


def _finite(value: object) -> bool:
    """Check whether a JSON value is a finite number.

    Args:
        value (object): Parsed value.

    Returns:
        bool: Whether the value is finite and not a boolean.
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_estimate(estimate: dict, repetitions: int = 10) -> None:
    """Check the saved repetition interval contract without recomputing it.

    Args:
        estimate (dict): Mean, interval, SD and nullable observations.
        repetitions (int): Number of declared paired repetitions.

    Returns:
        None: Raise when the saved estimate violates the plotting contract.
    """
    values = estimate["values"]
    if len(values) != repetitions or estimate["expected_n"] != repetitions:
        raise ValueError("Figures require every declared repetition.")
    if any(value is not None and not _finite(value) for value in values):
        raise ValueError("Repetition observations must be finite numbers or null.")
    count = sum(value is not None for value in values)
    if estimate["n"] != count:
        raise ValueError("Defined repetition counts disagree with saved observations.")
    fields = ("mean", "sd", "ci_lower", "ci_upper")
    if count < repetitions:
        if any(estimate[key] is not None for key in fields):
            raise ValueError("Incomplete metrics must not report partial aggregate intervals.")
    elif repetitions == 1:
        if not _finite(estimate["mean"]) or any(estimate[key] is not None for key in fields[1:]):
            raise ValueError("One repetition supports a mean but no across-repetition uncertainty.")
    elif not all(_finite(estimate[key]) for key in fields):
        raise ValueError("Complete summaries require finite estimates and intervals.")
    elif not estimate["ci_lower"] <= estimate["mean"] <= estimate["ci_upper"]:
        raise ValueError("Saved interval must enclose its estimate.")


def _method_color(method: str, colors: dict) -> str:
    """Assign a restrained family color to a model.

    Args:
        method (str): Method identity.
        colors (dict): Shared theme palette.

    Returns:
        str: Semantic color.
    """
    if method == "graph":
        return colors["proposed"]
    if method in {"mlp", "mlp_annotations"}:
        return colors["control"]
    return (
        colors["reference"]
        if method in {"no_change", "shared_shift", "known_drug", "ridge", "ridge_annotations"}
        else colors["ink"]
    )


def _estimate(
    ax,
    estimate: dict,
    y: float,
    color: str,
    scale: float = 1.0,
    points: bool = False,
    marker: str = "D",
) -> None:
    """Draw genuine observations, an estimate and its saved interval when available.

    Args:
        ax (Axes): Destination axes.
        estimate (dict): Validated estimate record.
        y (float): Row coordinate.
        color (str): Estimate color.
        scale (float): Display-unit multiplier.
        points (bool): Whether to show genuine repetition observations.
        marker (str): Aggregate marker, with a square reserved for the diagnostic.

    Returns:
        None: Add only marks supported by saved results.
    """
    if points and estimate["values"]:
        offsets = np.linspace(-0.21, 0.21, len(estimate["values"]))
        for value, offset in zip(estimate["values"], offsets, strict=True):
            if value is not None:
                ax.scatter(
                    value * scale,
                    y + offset,
                    s=10,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=0.6,
                    alpha=0.65,
                    zorder=2,
                )
    value = estimate["mean"]
    if value is None:
        return
    if estimate["ci_lower"] is not None:
        ax.errorbar(
            value * scale,
            y,
            xerr=[
                [(value - estimate["ci_lower"]) * scale],
                [(estimate["ci_upper"] - value) * scale],
            ],
            fmt="none",
            ecolor=color,
            elinewidth=1.0,
            capsize=2.0,
            zorder=3,
        )
    ax.scatter(value * scale, y, s=21, marker=marker, color=color, edgecolors="none", zorder=4)


def _limits(estimates: list[dict], scale: float = 1.0, points: bool = True) -> tuple[float, float]:
    """Choose limits retaining zero and every displayed estimate, interval and point.

    Args:
        estimates (list[dict]): Records displayed on comparable axes.
        scale (float): Display-unit multiplier.
        points (bool): Whether individual repetition values are displayed.

    Returns:
        tuple[float, float]: Padded lower and upper limits.
    """
    values = [0.0]
    for estimate in estimates:
        values.extend(
            value * scale
            for value in [
                estimate["mean"],
                estimate["ci_lower"],
                estimate["ci_upper"],
                *(estimate["values"] if points else []),
            ]
            if value is not None
        )
    low, high = min(values), max(values)
    span = high - low or 1.0
    return low - 0.08 * span, high + 0.08 * span


def _axes(
    ax,
    labels: list[str],
    letter: str,
    xlabel: str,
    limits: tuple,
    show_labels: bool,
    colors: dict,
    families: bool = False,
) -> None:
    """Apply aligned rows, panel geometry and minimal decorations.

    Args:
        ax (Axes): Destination axes.
        labels (list[str]): Short row labels.
        letter (str): Panel letter referenced by the external caption.
        xlabel (str): Displayed metric and units.
        limits (tuple): Horizontal limits.
        show_labels (bool): Whether to display shared row labels.
        colors (dict): Shared theme palette.
        families (bool): Whether to separate model families.

    Returns:
        None: Configure axes with a 10:7 width-to-height ratio.
    """
    ax.set(
        yticks=range(len(labels)),
        yticklabels=labels if show_labels else [],
        ylim=(len(labels) - 0.45, -0.55),
        xlim=limits,
        xlabel=xlabel,
    )
    ax.set_box_aspect(0.7)
    ax.set_title(letter, loc="left", pad=4)
    ax.tick_params(axis="y", length=0, labelsize=7.4)
    ax.tick_params(axis="x", labelsize=7)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", alpha=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    if families:
        for boundary in (2.5, 6.5):
            ax.axhline(boundary, color=colors["rule"], linewidth=0.5, zorder=0)


def _key(
    fig,
    colors: dict,
    preview: bool,
    repetitions: bool = False,
    diagnostic: bool = False,
    null_reference: bool = False,
) -> None:
    """Add a visible symbol key without scientific titles or footnotes.

    Args:
        fig (Figure): Figure receiving the key.
        colors (dict): Shared theme palette.
        preview (bool): Whether one original partition is available.
        repetitions (bool): Whether the figure contains repetition observations.
        diagnostic (bool): Whether a separate observed-response marker is present.
        null_reference (bool): Whether retrieval includes a compound-agnostic reference.

    Returns:
        None: Add a compact legend outside the plotting panels.
    """
    handles = [
        Line2D(
            [],
            [],
            marker="D",
            color=colors["ink"],
            linestyle="none" if preview else "-",
            markersize=4,
            label="Saved estimate" if preview else "Mean (interval when available)",
        )
    ]
    if not preview and repetitions:
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                markerfacecolor="none",
                color=colors["reference"],
                linestyle="none",
                markersize=3,
                label="Repetition",
            )
        )
    if diagnostic:
        handles.append(
            Line2D(
                [],
                [],
                marker="s",
                color=colors["held_out"],
                linestyle="none",
                markersize=4,
                label="Across-plate diagnostic",
            )
        )
    if null_reference:
        handles.append(
            Line2D(
                [],
                [],
                color=colors["reference"],
                linestyle="--",
                linewidth=0.8,
                label="Compound-agnostic MRR",
            )
        )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(handles),
        frameon=False,
        fontsize=7,
    )


def draw_results(results: dict, colors: dict):
    """Draw all-method paired RMSE and retrieval in four task-by-metric panels.

    Args:
        results (dict): Validated plotting records.
        colors (dict): Shared theme palette.

    Returns:
        Figure: Overview with no invented uncertainty in previews.
    """
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.95), layout="none")
    fig.subplots_adjust(left=0.18, right=0.985, top=0.96, bottom=0.20, hspace=0.43, wspace=0.16)
    for row, metric in enumerate(("rmse_improvement", "mrr")):
        estimates = [
            entry[metric]
            for panel in results["tasks"].values()
            for entry in panel["overview"].values()
        ]
        scale = 1000.0 if row == 0 else 1.0
        limits = _limits(estimates, scale, points=False)
        for col, task in enumerate(TASKS):
            panel, ax = results["tasks"][task], axes[row, col]
            for y, method in enumerate(METHOD_LABELS):
                if method in panel["overview"]:
                    _estimate(
                        ax,
                        panel["overview"][method][metric],
                        y,
                        _method_color(method, colors),
                        scale,
                    )
                else:
                    ax.text(
                        0.02,
                        y,
                        "n/a",
                        transform=ax.get_yaxis_transform(),
                        color=colors["muted"],
                        fontsize=7,
                        va="center",
                    )
            if row == 0:
                ax.axvline(0, color=colors["ink"], linewidth=0.7)
                label = "RMSE improvement (×10⁻³)"
            else:
                ax.axvline(
                    panel["overview"]["no_change"]["mrr"]["mean"],
                    color=colors["reference"],
                    linestyle="--",
                    linewidth=0.8,
                )
                label = f"Retrieval MRR ({panel['candidate_count']} candidates)"
            _axes(
                ax,
                list(METHOD_LABELS.values()),
                "ABCD"[row * 2 + col],
                label,
                limits,
                col == 0,
                colors,
                families=True,
            )
    _key(fig, colors, results["preview"], null_reference=True)
    return fig


def draw_contrasts(results: dict, colors: dict):
    """Draw annotation, edge and specificity comparisons with genuine repetitions.

    Args:
        results (dict): Validated plotting records.
        colors (dict): Shared theme palette.

    Returns:
        Figure: Six panels separating model families and the observed-response diagnostic.
    """
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 6.95), layout="none")
    fig.subplots_adjust(left=0.22, right=0.985, top=0.97, bottom=0.15, hspace=0.45, wspace=0.45)
    task_labels = ["Unseen compound", "Unseen cell line"]
    for col, method in enumerate(("ridge", "mlp")):
        ax = axes[0, col]
        name = f"{method}_annotation_increment"
        estimates = [results["tasks"][task]["contrasts"][name] for task in TASKS]
        for y, estimate in enumerate(estimates):
            _estimate(ax, estimate, y, _method_color(method, colors), 1000.0, points=True)
        ax.axvline(0, color=colors["ink"], linewidth=0.7)
        _axes(
            ax,
            task_labels,
            "AB"[col],
            f"{METHOD_LABELS[method]} RMSE improvement (×10⁻³)",
            _limits(estimates, 1000.0),
            col == 0,
            colors,
        )

    ax = axes[1, 0]
    graph_names = ("graph_vs_nodewise", "graph_vs_rewired")
    graph_estimates = [
        results["tasks"][task]["contrasts"][name] for task in TASKS for name in graph_names
    ]
    for y, estimate in enumerate(graph_estimates):
        _estimate(ax, estimate, y, colors["proposed"], 1000.0, points=True)
    ax.axvline(0, color=colors["ink"], linewidth=0.7)
    ax.axhline(1.5, color=colors["rule"], linewidth=0.6)
    _axes(
        ax,
        ["Compound: nodewise", "Compound: rewired", "Cell line: nodewise", "Cell line: rewired"],
        "C",
        "Graph RMSE improvement (×10⁻³)",
        _limits(graph_estimates, 1000.0),
        True,
        colors,
    )

    ax = axes[1, 1]
    observed = [results["tasks"][task]["empirical_specificity"] for task in TASKS]
    for y, estimate in enumerate(observed):
        _estimate(ax, estimate, y, colors["held_out"], points=True, marker="s")
        if estimate["mean"] is None:
            ax.text(
                0.04,
                y,
                "Not scored",
                transform=ax.get_yaxis_transform(),
                color=colors["muted"],
                fontsize=7,
                va="center",
            )
    ax.axvline(0, color=colors["ink"], linewidth=0.7)
    _axes(
        ax,
        ["Compound", "Cell line"],
        "D",
        "Observed: intact − shuffled MRR",
        _limits(observed),
        True,
        colors,
    )

    for col, task in enumerate(TASKS):
        panel, ax = results["tasks"][task], axes[2, col]
        for y, method in enumerate(METHOD_LABELS):
            if method in panel["specificity"]:
                _estimate(
                    ax,
                    panel["specificity"][method],
                    y,
                    _method_color(method, colors),
                    points=True,
                )
            else:
                ax.text(
                    0.02,
                    y,
                    "n/a",
                    transform=ax.get_yaxis_transform(),
                    color=colors["muted"],
                    fontsize=7,
                    va="center",
                )
        ax.axvline(0, color=colors["ink"], linewidth=0.7)
        _axes(
            ax,
            list(METHOD_LABELS.values()),
            "EF"[col],
            "Predicted: intact − shuffled MRR",
            _limits(list(panel["specificity"].values())),
            col == 0,
            colors,
            families=True,
        )
    _key(
        fig,
        colors,
        results["preview"],
        repetitions=True,
        diagnostic=any(
            panel["empirical_specificity"]["mean"] is not None
            for panel in results["tasks"].values()
        ),
    )
    return fig


TAHOE_TASKS = TASKS
TAHOE_METHODS = METHOD_LABELS


def load_response_results(source: Path) -> dict:
    """Read the retained paired RMSE and signed-L1 discrimination results.

    Args:
        source (Path): Compact published response summary.

    Returns:
        dict: Complete plotting records with unchanged saved intervals.
    """
    saved = json.loads(source.read_text())
    if saved["schema_version"] != "tahoe_response_figure_1" or saved["complete"] is not True:
        raise ValueError("Unknown or incomplete compact Tahoe figure data.")
    if set(saved["tasks"]) != set(TAHOE_TASKS):
        raise ValueError("Both Tahoe generalisation tasks are required.")
    for task, panel in saved["tasks"].items():
        expected = set(TAHOE_METHODS) - ({"known_drug"} if task == "unseen_compound" else set())
        if set(panel["methods"]) != expected or panel["reference"] not in expected:
            raise ValueError("All eligible methods and the selected reference must be retained.")
        if panel["candidate_count"] != (5 if task == "unseen_compound" else 24):
            raise ValueError("Candidate counts differ from the retained repeated benchmark.")
        for method, records in panel["methods"].items():
            for metric, estimate in records.items():
                values = np.asarray(estimate["values"], dtype=float)
                if (
                    len(values) != saved["expected_repetitions"]
                    or estimate["n"] != len(values)
                    or estimate["expected_n"] != len(values)
                    or not np.isfinite(values).all()
                    or not np.isclose(values.mean(), estimate["mean"], rtol=1e-12, atol=1e-14)
                    or not np.isfinite([estimate["ci_lower"], estimate["ci_upper"]]).all()
                    or estimate["ci_lower"] > estimate["ci_upper"]
                ):
                    raise ValueError(f"Incomplete saved estimate: {task}/{method}/{metric}.")
                if metric == "discrimination" and ((values < 0).any() or (values > 1).any()):
                    raise ValueError("Perturbation discrimination must lie between zero and one.")
        for reference in ("no_change", "shared_shift"):
            if not np.allclose(panel["methods"][reference]["discrimination"]["values"], 0.5):
                raise ValueError("Perturbation-agnostic predictions must average to chance.")
    return saved


def draw_response_results(saved: dict, colors: dict, width: float = WIDTH):
    """Draw all-method paired error and signed-rank discrimination on both Tahoe tasks.

    Args:
        saved (dict): Verified compact plotting records and selected-reference identities.
        colors (dict): Shared theme colors.
        width (float): Shared figure width in inches.

    Returns:
        Figure: Four panels with fixed method rows and a shared discrimination scale.
    """
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(width, 4.9), layout="none")
    figure.subplots_adjust(left=0.18, right=0.985, top=0.96, bottom=0.12, hspace=0.37, wspace=0.16)
    gains = [
        estimate["rmse_gain"][bound] * 1000
        for task in saved["tasks"].values()
        for estimate in task["methods"].values()
        for bound in ("ci_lower", "ci_upper")
    ]
    margin = (max(gains) - min(gains)) * 0.06
    for column, task in enumerate(TAHOE_TASKS):
        panel = saved["tasks"][task]
        for row, metric in enumerate(("rmse_gain", "discrimination")):
            axis = axes[row, column]
            scale = 1000 if row == 0 else 1
            for position, method in enumerate(TAHOE_METHODS):
                if method not in panel["methods"]:
                    axis.text(
                        0.02,
                        position,
                        "n/a",
                        transform=axis.get_yaxis_transform(),
                        va="center",
                        fontsize=7,
                        color=colors["muted"],
                    )
                    continue
                estimate = panel["methods"][method][metric]
                color = (
                    colors["proposed"]
                    if method == "graph"
                    else colors["control"]
                    if method in {"mlp", "mlp_annotations"}
                    else colors["reference"]
                    if method not in {"nodewise", "rewired"}
                    else colors["ink"]
                )
                axis.hlines(
                    position,
                    estimate["ci_lower"] * scale,
                    estimate["ci_upper"] * scale,
                    color=color,
                    linewidth=1.4,
                )
                axis.plot(
                    estimate["mean"] * scale,
                    position,
                    marker="D" if method == panel["reference"] else "o",
                    color=color,
                    markersize=4,
                    linestyle="none",
                )
            axis.axvline(
                0 if row == 0 else 0.5,
                color=colors["muted"],
                linestyle="--",
                linewidth=0.8,
                zorder=0,
            )
            axis.set_xlim((min(gains) - margin, max(gains) + margin) if row == 0 else (-0.03, 1.03))
            axis.set_ylim(len(TAHOE_METHODS) - 0.5, -0.5)
            axis.set_yticks(
                range(len(TAHOE_METHODS)),
                list(TAHOE_METHODS.values()) if column == 0 else [""] * len(TAHOE_METHODS),
            )
            axis.tick_params(axis="y", length=0)
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.set_box_aspect(1 / PANEL_ASPECT)
            axis.set_xlabel(
                "RMSE gain over selected reference (×10⁻³)"
                if row == 0
                else f"Perturbation discrimination\n({panel['candidate_count']} candidates)"
            )
            axis.text(
                -0.08,
                1.06,
                "ABCD"[row * 2 + column],
                transform=axis.transAxes,
                weight="bold",
                fontsize=10,
            )
    return figure


def load_tahoe_specificity(source: Path) -> dict:
    """Read saved signed-L1 identity gains and their conditional intervals.

    Args:
        source (Path): Harmonized Tahoe summary with repeated and across-plate scores.

    Returns:
        dict: Graph, selected-reference and observed-response estimates for each task.
    """
    saved = json.loads(source.read_text())
    if saved["schema_version"] != "tahoe_harmonized_mean_response_metrics_v1":
        raise ValueError("Drug-identity plotting requires the harmonized signed-L1 summary.")
    settings = saved["settings"]
    repetitions = settings["expected_repetitions"]
    if repetitions != 10 or settings["confidence_level"] != 0.95:
        raise ValueError("The figure describes ten repetitions with 95% intervals.")
    original = json.loads((source.parent / saved["original_results"]["repeated"]).read_text())
    records = {}
    for task, reference, candidates in (
        ("unseen_compound", "shared_shift", 5),
        ("unseen_line", "known_drug", 24),
    ):
        repeated = saved["repeated"][task]
        choices = original["tasks"][task]["selected_simple"]["choices"]
        if len(choices) != repetitions or set(choices) != {reference}:
            raise ValueError(f"The selected simple reference differs from the figure in {task}.")
        if repeated["candidate_count"] != candidates:
            raise ValueError(f"The candidate panel differs from the figure description in {task}.")
        records[task] = {
            "graph": repeated["specificity"]["graph"],
            "reference": repeated["specificity"][reference],
            "observed": saved["across_plate"]["tasks"][task]["specificity"],
        }
        for method, record in records[task].items():
            estimates = np.asarray(
                [record["ci_lower"], record["mean"], record["ci_upper"], record["sd"]],
                dtype=float,
            )
            if (
                record["n"] != repetitions
                or record["expected_n"] != repetitions
                or not np.isfinite(estimates).all()
                or not estimates[0] <= estimates[1] <= estimates[2]
                or estimates[3] < 0
            ):
                raise ValueError(f"Incomplete or invalid specificity estimate for {task}/{method}.")
    return records


def draw_specificity(records: dict, colors: dict, width: float = WIDTH):
    """Compare correct-versus-shuffled drug identity gains on a common scale.

    Args:
        records (dict): Saved estimates and intervals returned by the specificity reader.
        colors (dict): Semantic colors from the shared blog theme.
        width (float): Shared figure width in inches.

    Returns:
        Figure: Compact task panels separating predictors from observed-response checks.
    """
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(width, 2.45), layout="none")
    figure.subplots_adjust(left=0.235, right=0.985, bottom=0.25, top=0.83, wspace=0.16)
    positions = [2.0, 1.25, 0.2]
    labels = ["Biological graph", "Selected reference", "Observed across plates"]
    series = [
        ("graph", colors["proposed"], "o"),
        ("reference", colors["reference"], "s"),
        ("observed", colors["held_out"], "D"),
    ]
    for axis, task, heading in zip(
        axes, TAHOE_TASKS, ("A  Unseen compounds", "B  Unseen cell lines"), strict=True
    ):
        axis.axvline(0, color=colors["muted"], linewidth=0.8, zorder=0)
        axis.axhline(0.7, color=colors["rule"], linewidth=0.7, zorder=0)
        for y, (method, color, marker) in zip(positions, series, strict=True):
            record = records[task][method]
            mean, lower, upper = record["mean"], record["ci_lower"], record["ci_upper"]
            axis.errorbar(
                mean,
                y,
                xerr=[[mean - lower], [upper - mean]],
                fmt=marker,
                color=color,
                markersize=4.0 if method == "graph" else 3.0,
                elinewidth=1.5,
                capsize=2.5,
                capthick=1.1,
                barsabove=True,
                zorder=3,
            )
        axis.set_xlim(-0.06, 0.50)
        axis.set_ylim(-0.25, 2.5)
        axis.set_xticks([0, 0.2, 0.4], ["0.0", "0.2", "0.4"])
        axis.set_yticks(positions, labels)
        axis.tick_params(axis="y", length=0, pad=8, labelsize=7.5)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.grid(False)
        axis.text(0, 1.13, heading, transform=axis.transAxes, fontsize=8.3, weight="bold")
    figure.text(
        0.61, 0.06, "Discrimination gain from correct drug identity", ha="center", fontsize=8.5
    )
    return figure
