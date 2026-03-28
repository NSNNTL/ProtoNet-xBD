"""
plot_utils.py
Shared plotting utilities for reproducing all paper figures.
IEEE color palette and typography conventions.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── IEEE palette ──────────────────────────────────────────────────────────────
BLUE_DARK   = "#1F3864"
BLUE_MID    = "#2E75B6"
BLUE_LITE   = "#BDD7EE"
GRAY        = "#595959"
GRAY_LITE   = "#D9D9D9"
TEAL        = "#1D6C6C"
TEAL_LITE   = "#A8D5D5"
AMBER       = "#7F5217"
AMBER_LITE  = "#FCE4B0"
RED         = "#7B0000"
RED_LITE    = "#F4CCCC"
GREEN_DARK  = "#1E4620"
GREEN_LITE  = "#C6EFCE"
PURPLE      = "#3D1A78"
PURPLE_LITE = "#D9C8F5"
WHITE       = "#FFFFFF"

# Damage class colors (matching IEEE paper)
CLASS_COLORS = {
    "no-damage":    GRAY_LITE,
    "minor-damage": BLUE_LITE,
    "major-damage": AMBER_LITE,
    "destroyed":    RED_LITE,
}
CLASS_EDGES = {
    "no-damage":    GRAY,
    "minor-damage": BLUE_MID,
    "major-damage": AMBER,
    "destroyed":    RED,
}

# ── Global rcParams (IEEE style) ──────────────────────────────────────────────
def set_ieee_style():
    plt.rcParams.update({
        "font.family":      "serif",
        "font.serif":       ["Times New Roman", "DejaVu Serif"],
        "axes.spines.top":  False,
        "axes.spines.right": False,
        "figure.dpi":       300,
        "savefig.dpi":      300,
        "savefig.bbox":     "tight",
        "savefig.pad_inches": 0.05,
        "axes.grid":        True,
        "grid.alpha":       0.3,
        "grid.linewidth":   0.5,
    })


# ── Convenience helpers ───────────────────────────────────────────────────────
def save_figure(fig, path: str, close: bool = True):
    fig.savefig(path, facecolor="white")
    print(f"Saved: {path}")
    if close:
        plt.close(fig)


def legend_patches(labels, colors, edges=None):
    """Return list of mpatches for a custom legend."""
    patches = []
    for i, (lbl, col) in enumerate(zip(labels, colors)):
        ec = edges[i] if edges else "none"
        patches.append(mpatches.Patch(fc=col, ec=ec, label=lbl, linewidth=1))
    return patches


def annotate_bar(ax, bar, value: str, offset: float = 0.01, fontsize: int = 6):
    """Add a text label above/beside a bar."""
    ax.text(
        bar.get_width() + offset,
        bar.get_y() + bar.get_height() / 2,
        value, va="center", ha="left", fontsize=fontsize, color=GRAY,
    )


def improvement_arrow(ax, x, y_start, y_end, label: str, fontsize: int = 6):
    """Draw a vertical improvement arrow with a delta label."""
    ax.annotate(
        "", xy=(x, y_end), xytext=(x, y_start),
        arrowprops=dict(arrowstyle="-|>", color=GREEN_DARK, lw=1.2,
                        mutation_scale=8, connectionstyle="arc3,rad=0.0"),
    )
    mid_y = (y_start + y_end) / 2
    ax.text(x + 0.04, mid_y, label, fontsize=fontsize,
            color=GREEN_DARK, fontweight="bold", va="center")
