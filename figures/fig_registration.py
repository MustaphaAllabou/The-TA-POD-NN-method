"""
Figure of Section 4: why the dilation works, for both test cases (one row each).
    left : depth along the centre line of the main channel at four times, in the physical
           coordinate x; the dotted lines mark the fronts s_f(t);
    right: the same profiles in the reference coordinate xi = x / s_f: all the fronts are at
           xi = 1. Case A: nearly the same shape, only the amplitude grows (12 POD modes);
           case B: the flood peak still moves inside the wetted region (17 modes).
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from . import style

COLOURS = plt.get_cmap("viridis")([0.0, 0.3, 0.58, 0.8])


def plot(rows, folder, name="fig_registration"):
    """rows: list of (case label, x, xi, times, fronts, profiles, registered), one per case."""
    style.use()
    fig, ax = plt.subplots(len(rows), 2, figsize=(style.WIDTH["double"], 52 * len(rows) * style.MM),
                           squeeze=False)
    for r, (label, x, xi, times, fronts, profiles, registered) in enumerate(rows):
        for k, (t, s, h, w) in enumerate(zip(times, fronts, profiles, registered)):
            ax[r, 0].plot(x / 1000, h, color=COLOURS[k], label=rf"$t$ = {t / 60:.0f} min")
            ax[r, 0].axvline(s / 1000, color=COLOURS[k], lw=0.6, ls=":")
            ax[r, 1].plot(xi, w, color=COLOURS[k])
        ax[r, 1].axvline(1.0, color="k", lw=0.6, ls=":")
        # each row has its own x range (20 km for A, 30 km for B): label every row
        ax[r, 0].set(xlabel=r"$x$ (km)", ylabel=r"$h$ (m)", xlim=(0, x[-1] / 1000))
        ax[r, 1].set(xlabel=r"$\xi = x / s_f$", ylabel=r"$w_h^{\mathrm{d}}$ (m)", xlim=(0, 1.05))
        ax[r, 0].xaxis.set_major_locator(MultipleLocator(5))
        for a in ax[r]:
            a.set_ylim(bottom=0)
        ax[r, 0].legend(loc="upper right", title=label, title_fontsize=7.5)
    style.label_panels(ax.ravel())
    style.save(fig, folder, name)
