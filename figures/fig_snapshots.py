"""
Figure: the simulated scenarios, coloured by the final position of the front.
    (a) parameter space, (b) inflow hydrographs, (c) wetting fronts.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize

from . import style


def pad(bounds, fraction=0.03):
    """Bounds widened by a small margin, so that points on the edges stay visible."""
    a, b = bounds
    return a - fraction * (b - a), b + fraction * (b - a)


def plot(p, parameters, data, folder, name="fig_snapshots"):
    style.use()
    final = np.array([d["front"][-1] for d in data]) / 1000
    norm = Normalize(final.min(), final.max())
    cmap = plt.get_cmap("viridis")
    order = np.argsort(final)                       # long fronts drawn last (on top)

    fig, ax = plt.subplots(1, 3, figsize=(style.WIDTH["double"], 58 * style.MM))
    ax[0].scatter(parameters[:, 0], parameters[:, 1] / 60, c=final, cmap=cmap, norm=norm,
                  s=6, linewidths=0)
    for k in order:
        colour = cmap(norm(final[k]))
        ax[1].plot(data[k]["t"] / 60, data[k]["q_in"], color=colour, lw=0.4, alpha=0.6)
        ax[2].plot(data[k]["t"] / 60, data[k]["front"] / 1000, color=colour, lw=0.4, alpha=0.6)
    ax[2].axhline(p["length"] / 1000, color="k", lw=0.6, ls=":")

    t_end = p["t_end"] / 60
    ax[0].set(xlabel=style.QMAX_LABEL, ylabel=style.TIME_SCALE_LABEL[p["time_scale_name"]],
              xlim=pad(p["q_max_range"]), ylim=pad(np.array(p["time_scale_range"]) / 60))
    ax[1].set(xlabel=r"$t$ (min)", ylabel=style.Q_LABEL, xlim=(0, t_end))
    ax[2].set(xlabel=r"$t$ (min)", ylabel=r"front position $s_f$ (km)", xlim=(0, t_end),
              ylim=(0, p["length"] / 1000 * 1.03))
    for a in ax[1:]:
        a.set_xticks(range(0, int(t_end) + 1, 30))
    fig.colorbar(cm.ScalarMappable(norm, cmap), ax=ax, pad=0.01, fraction=0.025, aspect=30,
                 label=r"final front $s_f(T)$ (km)")
    style.label_panels(ax)
    style.save(fig, folder, name)
