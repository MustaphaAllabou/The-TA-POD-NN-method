"""
Graphical abstract (Elsevier: readable at 13 x 5 cm, at least 1328 x 531 pixels).

From left to right: the moving fronts in the physical space (many POD modes), the same
profiles registered by the dilation xi = x / s_f (few modes), the mass closure
s_f = V_in / A, and the ensemble flood forecast that the speed of the model allows.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from . import style

MM = style.MM


def plot(profiles, ensemble, folder, modes=(41, 12), name="graphical_abstract"):
    """profiles: output of workflow.registration_figure.profiles (case A);
    ensemble: (grid, flooded probability, number of members) of case B, or None."""
    style.use()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5})
    fig = plt.figure(figsize=(160 * MM, 60 * MM))
    try:
        fig.set_layout_engine(None)                       # axes placed by hand
    except AttributeError:
        pass
    left, width = [0.055, 0.295, 0.535, 0.775], [0.18, 0.18, 0.18, 0.215]
    bottom, height = 0.30, 0.55
    ax = [fig.add_axes([l, bottom, w, height]) for l, w in zip(left, width)]
    _, x, xi, times, fronts, phys, reg = profiles
    colours = plt.get_cmap("viridis")([0.0, 0.3, 0.58, 0.8])

    # 1. physical space: the fronts move
    for k in range(len(times)):
        ax[0].plot(x / 1000, phys[k], color=colours[k], lw=1.1)
    ax[0].set(xlabel=r"$x$ (km)", ylabel=r"$h$ (m)", xlim=(0, x[-1] / 1000), ylim=(0, None))

    # 2. reference space: the fronts are aligned at xi = 1
    for k in range(len(times)):
        ax[1].plot(xi, reg[k], color=colours[k], lw=1.1)
    ax[1].axvline(1.0, color="k", lw=0.6, ls=":")
    ax[1].set(xlabel=r"$\xi = x / s_f$", xlim=(0, 1.05), ylim=ax[0].get_ylim())

    # 3. mass closure: the area under the registered profile gives the front
    w = reg[-1]
    ax[2].fill_between(xi, 0, w, color=style.CHANNEL, alpha=0.8, lw=0)
    ax[2].plot(xi, w, color=colours[-1], lw=1.1)
    ax[2].text(0.45, 0.35 * np.max(w), r"$A$", ha="center", va="center", fontsize=11)
    ax[2].text(0.5, 1.12 * np.max(w), r"$s_f = V_{\mathrm{in}}(t;\boldsymbol{\mu})\,/\,A$",
               ha="center", va="bottom", fontsize=9)
    ax[2].set(xlabel=r"$\xi$", xlim=(0, 1.05), ylim=(0, 1.45 * np.max(w)))

    # 4. ensemble forecast: probability of flooding
    if ensemble is not None:
        grid, probability, members = ensemble
        x_edges = np.arange(grid.nx + 1) * grid.dx / 1000
        y_edges = np.arange(grid.ny + 1) * grid.dy
        image = ax[3].pcolormesh(x_edges, y_edges, probability, cmap="Blues", vmin=0, vmax=1,
                                 shading="flat", rasterized=True)
        ax[3].set(xlabel=r"$x$ (km)")
        ax[3].grid(False)
        inset = ax[3].inset_axes([0.52, 0.80, 0.42, 0.08])      # on the dry (white) part
        cbar = fig.colorbar(image, cax=inset, orientation="horizontal", ticks=[0, 1])
        cbar.ax.tick_params(labelsize=6, length=2, pad=1)
        cbar.ax.set_title("P(flooded)", fontsize=6.5, pad=2)
    else:
        ax[3].set_axis_off()

    # titles above, key numbers below
    titles = ["moving wetting fronts", r"dilation $\xi = x/s_f$", "mass-conservative closure",
              "ensemble flood forecast"]
    notes = [f"raw POD: {modes[0]} modes", f"registered POD: {modes[1]} modes",
             "front without a network", "10 000 events in 3 min"]
    for a, l, w, title, note in zip(ax, left, width, titles, notes):
        a.set_title(title, fontsize=8.5, fontweight="bold", pad=4)
        fig.text(l + w / 2, 0.07, note, ha="center", va="bottom", fontsize=8, color="0.15")
    for a in ax[1:]:                                      # same scale (b) or qualitative (c, d)
        a.tick_params(labelleft=False, left=False)
    for k in range(3):                                    # arrows between the panels
        x0, x1 = left[k] + width[k] + 0.010, left[k + 1] - 0.010
        fig.patches.append(FancyArrowPatch((x0, bottom + height / 2), (x1, bottom + height / 2),
                                           transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=10, lw=1.2, color="0.25"))
    style.save(fig, folder, name)
