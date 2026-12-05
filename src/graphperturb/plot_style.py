"""Shared typography, semantic colours and panel labels for inline analysis."""

import matplotlib
import matplotlib.pyplot as plt

WIDTH = 6.4
PANEL_ASPECT = 1.42
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#333333",
}
THEMES = {
    "light": {"ink": "#333333", "muted": "#6E7880", "rule": "#D0D5D9", "surface": "white"},
    "dark": {"ink": "#C9D1D9", "muted": "#8B949E", "rule": "#3D444D", "surface": "#0D1117"},
}
BASE_PARAMETERS = {
    "figure.figsize": (WIDTH, 4),
    "figure.dpi": 110,
    "figure.constrained_layout.use": True,
    "figure.autolayout": False,
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8,
    "axes.linewidth": 0.8,
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "lines.linewidth": 1.6,
    "lines.markersize": 5,
    "image.cmap": "viridis",
    "image.interpolation": "nearest",
    "grid.linewidth": 0.5,
}


def configure(theme: str = "light") -> dict[str, str]:
    """Apply the shared inline style and return colours for scientific roles.

    Args:
        theme (str): Light or dark notebook canvas.

    Returns:
        dict[str, str]: Shared semantic colours for every analysis module.
    """
    if theme not in THEMES:
        raise ValueError(f"Unknown figure theme {theme!r}; expected one of {tuple(THEMES)}.")
    tones = THEMES[theme]
    accent = PALETTE["sky"] if theme == "dark" else PALETTE["blue"]
    plt.style.use("default")
    plt.rcParams.update(BASE_PARAMETERS)
    plt.rcParams.update(
        {
            "axes.prop_cycle": matplotlib.cycler(color=list(PALETTE.values())),
            "text.color": tones["ink"],
            "axes.edgecolor": tones["ink"],
            "axes.labelcolor": tones["ink"],
            "xtick.color": tones["ink"],
            "ytick.color": tones["ink"],
            "axes.facecolor": tones["surface"],
            "figure.facecolor": tones["surface"],
            "grid.color": tones["rule"],
        }
    )
    return {
        **tones,
        "accent": accent,
        "proposed": accent,
        "graph": accent,
        "control": PALETTE["green"],
        "reference": tones["muted"],
        "released": PALETTE["red"],
        "margin": PALETTE["orange"],
        "population_a": accent,
        "population_b": PALETTE["green"],
        "population_c": PALETTE["orange"],
        "uncertainty": PALETTE["purple"],
        "observed": accent,
        "held_out": PALETTE["orange"],
        "neutral": "#F4F5F6",
        "annotation_ink": PALETTE["gray"],
    }


def panel_letter(ax, letter: str, colors: dict[str, str]) -> None:
    """Place a panel identifier above the left edge of an axis.

    Args:
        ax (Axes): Panel receiving the identifier.
        letter (str): Identifier used by the accompanying explanation.
        colors (dict[str, str]): Shared semantic colours.

    Returns:
        None: Annotate the axis in place.
    """
    ax.text(0, 1.04, letter, transform=ax.transAxes, weight="bold", size=10, color=colors["ink"])
