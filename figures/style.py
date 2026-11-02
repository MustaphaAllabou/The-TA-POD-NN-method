"""
Common style of all the figures of the paper (Elsevier, Environmental Modelling & Software).

    * widths of the journal: one column 90 mm, 1.5 column 140 mm, two columns 190 mm;
      the figures are drawn at their final size, so 8 pt here = 8 pt in the paper;
    * Times-like font (STIX, shipped with matplotlib), as the text of the journal;
    * Okabe-Ito colours: readable by colour-blind readers and in grey levels;
    * the same colour for a given method in every figure (COLOURS);
    * no title: the caption is written in LaTeX; panels are labelled (a), (b), ...;
    * saved as PNG only, at 600 dpi (sharp lines and text once printed).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MM = 1.0 / 25.4                                             # millimetres -> inches
WIDTH = dict(single=90 * MM, onehalf=140 * MM, double=190 * MM)

# Okabe-Ito palette
BLUE, VERMILLION, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
ORANGE, SKY, YELLOW, BLACK, GREY = "#E69F00", "#56B4E9", "#F0E442", "#000000", "#8C8C8C"
CYCLE = [BLUE, VERMILLION, GREEN, PURPLE, ORANGE, SKY, BLACK]

# one colour per method, in every figure
COLOURS = {"HF": BLACK, "POD-NN": VERMILLION, "TA, NN front": BLUE,
           "TA, mass closure": GREEN, "TA-EA": PURPLE, "projection": GREY}

# land and water (geometry)
FLOODPLAIN, CHANNEL, WATER = "#E3D3B0", "#9CC3DE", "#3A7DB8"


def use():
    """Apply the style (call once, before creating the figures)."""
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.direction": "in", "ytick.direction": "in",
        "axes.grid": True, "grid.linewidth": 0.4, "grid.alpha": 0.35,
        "axes.prop_cycle": plt.cycler(color=CYCLE),
        "legend.frameon": False, "legend.handlelength": 1.8,
        "figure.constrained_layout.use": True,
        "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def label_panels(axes, x=-0.02, y=1.02):
    """Write (a), (b), ... above the top-left corner of each axis."""
    for k, ax in enumerate(axes):
        ax.text(x, y, f"({chr(97 + k)})", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, fontweight="bold")


def save(fig, folder, name):
    """Save as PNG (600 dpi)."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name + ".png")
    fig.savefig(path)
    plt.close(fig)
    print("  figure:", path)


# axis labels used in several figures
Q_LABEL = r"$Q_\mathrm{in}$ (m$^3$ s$^{-1}$)"
QMAX_LABEL = r"$Q_\mathrm{max}$ (m$^3$ s$^{-1}$)"
TIME_SCALE_LABEL = {"tau": r"$\tau$ (min)", "t_peak": r"$t_\mathrm{p}$ (min)"}
