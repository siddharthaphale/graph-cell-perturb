"""Illustrate holdouts, graph controls and response specificity."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

from graphperturb.plot_style import WIDTH, panel_letter

ILLUSTRATION_SEED = 224


PERTURBATION_CENTRES = np.array([[3.4, 1.1], [4.1, 0.2], [3.3, -1.3]])


CONTROL_CENTRE = np.zeros(2)


def diagram_axis(fig: Figure, bounds: tuple[float, float, float, float]) -> Axes:
    """Create a diagram canvas with coordinates in the unit square.

    Args:
        fig (Figure): Figure receiving the canvas.
        bounds (tuple[float, float, float, float]): Left, bottom, width and height.

    Returns:
        Axes: An axis without spines, ticks or automatic layout adjustments.
    """
    ax = fig.add_axes(bounds)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    return ax


def box(
    ax: Axes,
    bounds: tuple[float, float, float, float],
    label: str,
    color: str,
    *,
    fontsize: float = 8.5,
) -> None:
    """Draw a lightly tinted, labelled rectangular component.

    Args:
        ax (Axes): Diagram canvas.
        bounds (tuple[float, float, float, float]): Left, bottom, width and height.
        label (str): Centred component label.
        color (str): Outline and tint color.
        fontsize (float): Label size in points.

    Returns:
        None: Add the component to the canvas.
    """
    x, y, width, height = bounds
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            edgecolor=color,
            facecolor=to_rgba(color, 0.07),
            linewidth=1.0,
        )
    )
    ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", size=fontsize)


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str,
    *,
    dashed: bool = False,
    width: float = 1.1,
    clearance: float = 4,
) -> None:
    """Draw an arrow between diagram coordinates.

    Args:
        ax (Axes): Diagram or data canvas.
        start (tuple[float, float]): Arrow origin.
        end (tuple[float, float]): Arrow endpoint.
        color (str): Arrow color.
        dashed (bool): Whether the arrow uses a dashed line.
        width (float): Line width in points.
        clearance (float): Gap at each endpoint in points.

    Returns:
        None: Add the arrow to the canvas.
    """
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=width,
            linestyle="--" if dashed else "-",
            color=color,
            shrinkA=clearance,
            shrinkB=clearance,
        )
    )


def draw_generalisation(colors: dict[str, str]) -> Figure:
    """Draw prediction inputs beside a perturbation-by-context holdout grid.

    Args:
        colors (dict[str, str]): Shared theme colors.

    Returns:
        Figure: Two conceptual panels with explicit training and held-out cells.
    """
    fig = plt.figure(figsize=(WIDTH, 2.8), layout="none")
    inputs = diagram_axis(fig, (0.035, 0.19, 0.40, 0.68))
    grid = diagram_axis(fig, (0.535, 0.19, 0.435, 0.68))
    panel_letter(inputs, "A", colors)
    panel_letter(grid, "B", colors)

    box(inputs, (0.07, 0.72, 0.86, 0.23), "Measurements of\ncontrol cells", colors["observed"])
    box(
        inputs,
        (0.07, 0.39, 0.86, 0.23),
        "Perturbation description\nGene, compound, dose, …",
        colors["population_b"],
    )
    inputs.plot([0.94, 0.99, 0.99], [0.835, 0.835, 0.125], color=colors["muted"], lw=1.1)
    arrow(inputs, (0.99, 0.125), (0.94, 0.125), colors["muted"], clearance=0)
    arrow(inputs, (0.50, 0.38), (0.50, 0.24), colors["muted"])
    box(
        inputs,
        (0.07, 0.01, 0.86, 0.23),
        "Response prediction\nExpression · state · viability",
        colors["ink"],
    )

    left, bottom, cell = 0.31, 0.17, 0.205
    grid.text(left + cell * 1.5, 1.0, "Perturbation", ha="center", size=8.5)
    for col, label in enumerate(["A", "B", "C"]):
        grid.text(left + (col + 0.5) * cell, 0.88, label, ha="center", weight="bold")
    for row, label in enumerate(["Context 1", "Context 2", "New context"]):
        y = bottom + (2 - row) * cell
        grid.text(left - 0.04, y + cell / 2, label, ha="right", va="center", size=7.5)
        for col in range(3):
            x = left + col * cell
            observed = row < 2 and col < 2
            color = colors["observed"] if observed else colors["held_out"]
            grid.add_patch(
                Rectangle(
                    (x + 0.012, y + 0.012),
                    cell - 0.024,
                    cell - 0.024,
                    edgecolor=color,
                    facecolor=to_rgba(color, 0.22 if observed else 0.04),
                    linewidth=1.1,
                    linestyle="-" if observed else "--",
                )
            )
            code = (
                "•"
                if observed
                else "Both"
                if row == 2 and col == 2
                else "Context"
                if row == 2
                else "Pert."
            )
            grid.text(
                x + cell / 2, y + cell / 2, code, ha="center", va="center", size=8, color=color
            )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=colors["observed"],
                marker="s",
                ls="",
                label="Measured training condition",
            ),
            Line2D(
                [],
                [],
                color=colors["held_out"],
                marker="s",
                markerfacecolor="none",
                ls="",
                label="Held-out response",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.53, 0.015),
        ncol=2,
        frameon=False,
    )
    return fig


def draw_graph_information(colors: dict[str, str]) -> Figure:
    """Separate supplied information from graph computation and its controls.

    Args:
        colors (dict[str, str]): Shared theme colors.

    Returns:
        Figure: Shared input routes above three matched graph illustrations.
    """
    fig = plt.figure(figsize=(WIDTH, 4.8), layout="none")
    ax = diagram_axis(fig, (0.025, 0.03, 0.95, 0.94))
    box(
        ax,
        (0.025, 0.875, 0.30, 0.10),
        "Cellular + perturbation\nmeasurements / descriptors",
        colors["observed"],
        fontsize=8,
    )
    box(ax, (0.50, 0.875, 0.37, 0.10), "Biological annotations", colors["population_b"])
    arrow(ax, (0.175, 0.865), (0.175, 0.80), colors["muted"])
    arrow(ax, (0.60, 0.865), (0.60, 0.80), colors["population_b"])
    box(
        ax,
        (0.025, 0.70, 0.74, 0.10),
        "Shared input features\nIncluding fixed annotation-derived features",
        colors["observed"],
    )
    # The edge input remains explicit: source-matched information is not a claim
    # that two different representations contain exactly equivalent information.
    ax.plot([0.88, 0.96, 0.96], [0.925, 0.925, 0.64], color=colors["population_b"], lw=1)
    arrow(ax, (0.96, 0.64), (0.85, 0.64), colors["population_b"])
    ax.text(
        0.91, 0.76, "Graph\nedges", ha="center", va="center", size=8, color=colors["population_b"]
    )

    arrow(ax, (0.23, 0.69), (0.23, 0.645), colors["muted"])
    arrow(ax, (0.69, 0.69), (0.69, 0.645), colors["muted"])
    ax.text(0.23, 0.62, "Linear model / MLP", ha="center", weight="bold", size=9)
    ax.text(0.69, 0.62, "Graph neural network", ha="center", weight="bold", size=9)
    ax.text(0.23, 0.575, "Prediction from supplied features", ha="center", size=7.5)
    ax.text(0.69, 0.575, "Messages → aggregate → update", ha="center", size=7.5)
    arrow(ax, (0.23, 0.56), (0.23, 0.53), colors["muted"])
    arrow(ax, (0.69, 0.56), (0.69, 0.53), colors["muted"])
    box(ax, (0.055, 0.47, 0.35, 0.06), "Predicted response", colors["ink"])
    box(ax, (0.515, 0.47, 0.35, 0.06), "Predicted response", colors["ink"])

    ax.plot([0.025, 0.975], [0.43, 0.43], color=colors["rule"], lw=0.8)
    ax.text(
        0.50,
        0.39,
        "Graph controls retain node features, transformations and readout",
        ha="center",
        size=8,
    )
    node_colors = {
        "A": colors["population_a"],
        "B": colors["population_b"],
        "C": colors["population_c"],
        "D": colors["uncertainty"],
    }
    # Both directed graphs use one relation. Swapping destinations preserves
    # every node's in/out degree; the nodewise control retains node processing
    # and readout but has no messages between distinct nodes.
    graph_controls = (
        (0.17, "Biological edges", (("A", "C"), ("B", "D")), "Original neighbours"),
        (0.50, "Nodewise", (), "No cross-gene messages"),
        (0.83, "Rewired edges", (("A", "D"), ("B", "C")), "Same directed degrees"),
    )
    for centre, label, edges, explanation in graph_controls:
        ax.text(centre, 0.335, label, ha="center", weight="bold", size=8.5)
        locations = {
            "A": (centre - 0.07, 0.255),
            "B": (centre + 0.07, 0.255),
            "C": (centre - 0.07, 0.125),
            "D": (centre + 0.07, 0.125),
        }
        for source, target in edges:
            arrow(ax, locations[source], locations[target], colors["muted"], clearance=13)
        for name, (x, y) in locations.items():
            color = node_colors[name]
            ax.add_patch(
                Ellipse(
                    (x, y),
                    width=0.054,
                    height=0.073,
                    edgecolor=color,
                    facecolor=to_rgba(color, 0.12),
                    lw=1.2,
                )
            )
            ax.text(x, y, name, ha="center", va="center", color=color, weight="bold")
        ax.text(centre, 0.045, explanation, ha="center", size=7.5)
    return fig


def response_clouds() -> list[np.ndarray]:
    """Construct equal-sized synthetic clouds with exact specified means.

    Returns:
        list[np.ndarray]: Control cloud followed by the A, B and C response clouds.
    """
    rng = np.random.default_rng(ILLUSTRATION_SEED)
    clouds = []
    for centre in [CONTROL_CENTRE, *PERTURBATION_CENTRES]:
        offsets = rng.normal(0, 0.12, size=(24, 2))
        offsets -= offsets.mean(axis=0)
        clouds.append(centre + offsets)
    return clouds


def draw_response_panel(ax: Axes, colors: dict[str, str], fraction: float) -> None:
    """Draw fixed responses and arrows from a movable reference point.

    Args:
        ax (Axes): Panel receiving the clouds and vectors.
        colors (dict[str, str]): Shared theme colors.
        fraction (float): Interpolation from control mean (0) to mean across perturbations (1).

    Returns:
        None: Draw illustrative responses without numerical evaluation scores.
    """
    mean = PERTURBATION_CENTRES.mean(axis=0)
    origin = (1 - fraction) * CONTROL_CENTRE + fraction * mean
    palette = [colors["muted"], *[colors[f"population_{letter}"] for letter in "abc"]]
    for cloud, color in zip(response_clouds(), palette, strict=True):
        ax.scatter(*cloud.T, s=8, color=color, alpha=0.32, linewidths=0, zorder=1)
    for centre, label, color in zip(PERTURBATION_CENTRES, "ABC", palette[1:], strict=True):
        arrow(ax, tuple(origin), tuple(centre), color, width=1.25)
        ax.scatter(*centre, s=36, color=color, edgecolor=colors["ink"], linewidth=0.4, zorder=4)
        ax.text(centre[0] + 0.23, centre[1] + 0.10, label, color=color, size=8, weight="bold")
    ax.scatter(
        *CONTROL_CENTRE, marker="o", s=32, facecolor="none", edgecolor=colors["muted"], zorder=4
    )
    ax.text(0.05, -0.39, "Control cells", color=colors["muted"], ha="center", size=7.5)
    ax.scatter(*mean, marker="D", s=37, color=colors["ink"], zorder=5)
    if fraction < 1:
        arrow(ax, tuple(origin), tuple(mean), colors["ink"], dashed=True, width=1.2)
    ax.set(xlim=(-0.6, 4.8), ylim=(-1.85, 1.9), xticks=[], yticks=[])
    ax.set_aspect("equal")
    ax.set_xlabel("Expression coordinate 1", labelpad=5)
    ax.set_ylabel("Expression coordinate 2", labelpad=5)
    ax.spines[["left", "bottom"]].set_color(colors["rule"])


def draw_shared_response(colors: dict[str, str]) -> Figure:
    """Contrast control-referenced shifts with perturbation-specific differences.

    Args:
        colors (dict[str, str]): Shared theme colors.

    Returns:
        Figure: Two panels with identical points and different reference origins.
    """
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), layout="none")
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.22, top=0.88, wspace=0.24)
    for ax, letter, fraction in zip(axes, "AB", (0.0, 1.0), strict=True):
        draw_response_panel(ax, colors, fraction)
        panel_letter(ax, letter, colors)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=colors[f"population_{letter.lower()}"],
                marker="o",
                ls="",
                label=f"Perturbation {letter}",
            )
            for letter in "ABC"
        ]
        + [
            Line2D(
                [], [], color=colors["ink"], marker="D", ls="", label="Mean across perturbations"
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=4,
        frameon=False,
    )
    return fig
