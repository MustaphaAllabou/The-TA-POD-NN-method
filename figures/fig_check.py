"""
Figure: the four corners of the parameter range.
    (a) inflow hydrographs, (b) wetting front, (c) flood envelope max_t h
        (solid: main channel, dashed: floodplain).
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from . import style


def plot(solver, p, corners, runs, floodplain_row, folder, name="fig_check_corners"):
    """corners: list of (Q_max, time scale); runs: matching outputs of solver.run."""
    style.use()
    fig, ax = plt.subplots(1, 3, figsize=(style.WIDTH["double"], 64 * style.MM))
    ts_symbol = {"tau": r"\tau", "t_peak": r"t_\mathrm{p}"}[p["time_scale_name"]]
    for k, ((q_max, ts), r) in enumerate(zip(corners, runs)):
        c = style.CYCLE[k]
        label = rf"$Q_\mathrm{{max}}$ = {q_max:.0f}, ${ts_symbol}$ = {ts / 60:.0f} min"
        ax[0].plot(r["t"] / 60, r["q_in"], color=c)
        ax[1].plot(r["t"] / 60, r["front"] / 1000, color=c, label=label)
        ax[2].plot(solver.x / 1000, r["h"][:, solver.front_row].max(axis=0), color=c)
        ax[2].plot(solver.x / 1000, r["h"][:, floodplain_row].max(axis=0), color=c, ls="--")

    ax[1].axhline(p["length"] / 1000, color="k", lw=0.6, ls=":")
    ax[1].text(p["t_end"] / 60 - 2, p["length"] / 1000, "end of the domain", va="top", ha="right", fontsize=7)
    ax[2].axhline(p["bank_height"], color="k", lw=0.6, ls=":")

    ax[0].set(xlabel=r"$t$ (min)", ylabel=style.Q_LABEL)
    ax[1].set(xlabel=r"$t$ (min)", ylabel=r"front position $s_f$ (km)", ylim=(0, None))
    ax[2].set(xlabel=r"$x$ (km)", ylabel=r"maximum depth $\mathrm{max}_t\,h$ (m)",
              xlim=(0, p["length"] / 1000))
    fig.legend(*ax[1].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    t_end = p["t_end"] / 60
    for a in ax[:2]:
        a.set_xlim(0, t_end)
        a.set_xticks(range(0, int(t_end) + 1, 30))
    ax[2].legend([Line2D([], [], color="k"), Line2D([], [], color="k", ls="--"),
                  Line2D([], [], color="k", lw=0.6, ls=":")],
                 ["main channel", "floodplain", "bank height"], loc="upper right")
    ax[1].yaxis.set_major_locator(MultipleLocator(5))
    style.label_panels(ax)
    style.save(fig, folder, name)
