"""Shared layout of the 2 x 2 summary figures (probability vs observed frequency)."""
import numpy as np

TOXIN_LABEL = {"PSP": "PST", "DSP": "DST"}
STRATEGY_LABEL = {"norkyst": "Norkyst", "nfsa": "Norkyst+NFSA"}


def style_probability_axes(ax, row, col, *, xlabel, lower):
    """Equal 0-100 % axes with grid; axis labels on the bottom row and left column."""
    ax.set_xlim(lower, 100)
    ax.set_ylim(lower, 100)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_aspect("equal")
    ax.grid(True, ls=":", lw=1, alpha=0.7)
    if row == 1:
        ax.set_xlabel(xlabel, weight="bold")
    if col == 0:
        ax.set_ylabel("Observed frequency (%)", weight="bold")


def panel_title(ax, letter, toxin, strategy, fontsize):
    """Bold panel title in the top-left corner, e.g. "(a) PST, Norkyst"."""
    ax.text(0.02, 0.98, f"({letter}) {TOXIN_LABEL[toxin]}, {STRATEGY_LABEL[strategy]}",
            transform=ax.transAxes, ha="left", va="top", fontsize=fontsize, weight="bold")
