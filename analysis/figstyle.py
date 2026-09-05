"""House style for the manuscript figures (Seba's indications).

Full-page figures are 180 mm wide including margins; tick and axis labels are
8 pt; subpanels carry a bold letter and no title; legends go below the panels,
outside the axes, and are also written to a separate file so they can be
placed by hand. Import and call `use()` before drawing.
"""
from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4
FULL_WIDTH = 180 * MM
FONT = 8


def use():
    plt.rcParams.update({
        "font.size": FONT, "axes.labelsize": FONT, "axes.titlesize": FONT,
        "xtick.labelsize": FONT, "ytick.labelsize": FONT, "legend.fontsize": FONT,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
        "lines.markersize": 3, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def letter(ax, l, dx=-0.22, dy=1.02):
    ax.text(dx, dy, l, transform=ax.transAxes, fontweight="bold", fontsize=FONT + 1, va="bottom", ha="left")


def legend_below(fig, ax, handles, labels, ncol, y=-0.28):
    """Legend centered under `ax`, outside the axes, in figure coordinates."""
    bb = ax.get_position()
    return fig.legend(handles, labels, loc="upper center", ncol=ncol,
                      bbox_to_anchor=((bb.x0 + bb.x1) / 2, bb.y0 + y * bb.height), bbox_transform=fig.transFigure,
                      handlelength=2.0, columnspacing=1.0, handletextpad=0.5)


def save_legend(handles, labels, path, ncol=1):
    """The same legend alone, for placement with another program."""
    fig = plt.figure(figsize=(FULL_WIDTH / 2, 0.3 + 0.16 * (len(labels) // ncol + 1)))
    fig.legend(handles, labels, loc="center", ncol=ncol, handlelength=2.0, columnspacing=1.0, handletextpad=0.5)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def save(fig, path_no_ext):
    """Saved at the declared figure size, so a full-page figure is exactly 180 mm wide."""
    fig.savefig(path_no_ext + ".pdf")
    fig.savefig(path_no_ext + ".png", dpi=300)
    print("wrote", os.path.relpath(path_no_ext) + ".{pdf,png}")
