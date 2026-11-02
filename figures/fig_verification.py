"""
Figure of Appendix A: verification of the high-fidelity solver.
    (a) dam break on a dry bed (Ritter): depth profiles on three grids and exact solution;
    (b) L1 error against the cell size, Ritter and Thacker, with a slope-1 guide;
    (c) planar surface in a paraboloid (Thacker): section y = L/2, finest grid and exact;
    (d) test case: front of the central scenario on the paper mesh and on refined meshes,
        as a difference to the finest mesh.
"""
import matplotlib.pyplot as plt
import numpy as np

from . import style

GRID_STYLES = (dict(color=style.ORANGE, ls="-"), dict(color=style.VERMILLION, ls="-"),
               dict(color=style.BLUE, ls="-"))


def plot(ritters, thackers, mesh, folder, name="fig_verification"):
    style.use()
    fig, ax = plt.subplots(2, 2, figsize=(style.WIDTH["double"], 110 * style.MM))
    ax = ax.ravel()

    # (a) Ritter
    for r, st in zip(ritters, GRID_STYLES):
        ax[0].plot(r["x"], r["h"], lw=0.9, label=rf"$\Delta x$ = {r['dx']:g} m", **st)
    ax[0].plot(ritters[-1]["x"], ritters[-1]["exact"], color="k", ls="--", lw=0.8, label="exact")
    ax[0].set(xlabel=r"$x$ (m)", ylabel=r"$h$ (m)", xlim=(0, ritters[0]["x"][-1]))
    ax[0].legend(loc="upper right")

    # (b) convergence
    for runs, key, text, marker, colour in (
            (ritters, "l1", "dam break (Ritter)", "o", style.VERMILLION),
            (thackers, "l1", "paraboloid (Thacker)", "s", style.BLUE)):
        dx = np.array([r["dx"] for r in runs])
        e = np.array([r[key] if np.isscalar(r[key]) else r[key][-1] for r in runs])
        ax[1].loglog(dx / dx.min(), 100 * e, marker=marker, color=colour, label=text)
        ax[1].loglog(dx / dx.min(), 100 * e[-1] * dx / dx.min(), color=colour, lw=0.6, ls=":")
    ax[1].set(xlabel=r"$\Delta x / \Delta x_\mathrm{finest}$", ylabel=r"$L^1$ error on $h$ (%)")
    ax[1].set_xticks([1, 2, 4], ["1", "2", "4"])
    ax[1].minorticks_off()
    ax[1].legend(loc="center left", title="dotted: first order", title_fontsize=6.5)

    # (c) Thacker, finest grid, half and one period
    r = thackers[-1]
    ax[2].fill_between(r["x"], r["z_section"], r["z_section"].min(), color=style.FLOODPLAIN, lw=0)
    for i, colour, text in ((2, style.ORANGE, r"$t = T/2$"), (4, style.BLUE, r"$t = T$")):
        surface = np.where(r["h_section"][i] > 1e-3, r["z_section"] + r["h_section"][i], np.nan)
        exact = np.where(r["exact_section"][i] > 0, r["z_section"] + r["exact_section"][i], np.nan)
        ax[2].plot(r["x"], surface, color=colour, label=text)
        ax[2].plot(r["x"], exact, color="k", ls="--", lw=0.7)
    ax[2].plot([], [], color="k", ls="--", lw=0.7, label="exact")
    ax[2].set(xlabel=r"$x - L/2$ (m)", ylabel=r"$z,\ z + h$ (m)", xlim=(-1.6, 1.6),
              ylim=(r["z_section"].min(), 0.12))
    ax[2].legend(loc="upper center", ncol=3)

    # (d) mesh convergence on the test case
    finest = mesh["runs"][-1]
    for run, st in zip(mesh["runs"][:-1], GRID_STYLES):
        ax[3].plot(run["t"] / 60, run["front"] - finest["front"], lw=0.9,
                   label=rf"{run['dx']:g} m $\times$ {run['dy']:g} m", **st)
    ax[3].axhline(0.0, color="k", lw=0.5)
    ax[3].set(xlabel=r"$t$ (min)", ylabel=r"$s_f - s_f^\mathrm{finest}$ (m)",
              xlim=(0, finest["t"][-1] / 60))
    ax[3].legend(loc="lower left",
                 title=rf"finest: {finest['dx']:g} m $\times$ {finest['dy']:g} m", title_fontsize=6.5)

    style.label_panels(ax)
    style.save(fig, folder, name)
