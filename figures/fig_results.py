"""
Figures of the results (Section 6). See workflow/figures_results.py.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, ScalarFormatter

from . import style

MODELS = (("podnn", "POD-NN", style.COLOURS["POD-NN"], "-"),
          ("ta_mass", "TA-POD-NN", style.COLOURS["TA, mass closure"], "--"))
FLOOR = 1e-3            # smallest error drawn on the maps (1 mm, or 1e-3 m2/s)


# ==============================================================================
def profiles(grid, t, front, p, folder, name="fig_profiles"):
    """Depth on the centre line of the main channel at three instants."""
    style.use()
    row = grid.ny // 2
    x = grid.x / 1000
    fig, ax = plt.subplots(1, 3, figsize=(style.WIDTH["double"], 55 * style.MM), sharey=True)
    for j in range(3):
        ax[j].plot(x, p["true"][j, 0, row], color=style.COLOURS["HF"], lw=1.6, label="high fidelity")
        for key, label, colour, ls in MODELS:
            ax[j].plot(x, p[key][j, 0, row], color=colour, ls=ls, lw=0.9, label=label)
        ax[j].axhline(0.0, color="k", lw=0.4)
        ax[j].set(xlabel=r"$x$ (km)", xlim=(0, x[-1] + 0.5 * grid.dx / 1000))
        ax[j].text(0.97, 0.95, rf"$t$ = {t[j] / 60:.0f} min", transform=ax[j].transAxes,
                   ha="right", va="top")
    ax[0].set_ylabel(r"$h$, main channel (m)")
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    style.label_panels(ax)
    style.save(fig, folder, name)


def fields(grid, t, front, p, v, variable, folder):
    """Maps of one variable: high fidelity, then the absolute errors (log scale)."""
    style.use()
    labels = {"h": (r"$h$ (m)", r"$|\varepsilon_h|$ (m)"),
              "hu": (r"$hu$ (m$^2$ s$^{-1}$)", r"$|\varepsilon_{hu}|$ (m$^2$ s$^{-1}$)"),
              "hv": (r"$hv$ (m$^2$ s$^{-1}$)", r"$|\varepsilon_{hv}|$ (m$^2$ s$^{-1}$)")}[variable]
    x_edges = np.arange(grid.nx + 1) * grid.dx / 1000
    y_edges = np.arange(grid.ny + 1) * grid.dy
    true = p["true"][:, v]
    errors = [np.maximum(np.abs(p[key][:, v] - true), FLOOR) for key, *_ in MODELS]
    top = max(10 * FLOOR, max(e.max() for e in errors))
    norm_error = LogNorm(vmin=FLOOR, vmax=top)
    if variable == "h":
        ref = dict(vmin=0.0, vmax=true.max(), cmap="viridis")
    else:
        bound = np.abs(true).max()
        ref = dict(vmin=-bound, vmax=bound, cmap="RdBu_r")

    fig, ax = plt.subplots(3, 3, figsize=(style.WIDTH["double"], 72 * style.MM),
                           sharex=True, sharey=True)
    for j in range(3):
        im_ref = ax[j, 0].pcolormesh(x_edges, y_edges, true[j], shading="flat", rasterized=True, **ref)
        for c, e in enumerate(errors, start=1):
            im_err = ax[j, c].pcolormesh(x_edges, y_edges, e[j], norm=norm_error, cmap="magma",
                                         shading="flat", rasterized=True)
        for c in range(3):
            ax[j, c].axvline(front[j] / 1000, color="w", lw=0.6, ls=":")
            ax[j, c].grid(False)
            ax[j, c].set_yticks([0, 150, 300])
        ax[j, 0].set_ylabel(f"$t$ = {t[j] / 60:.0f} min\n$y$ (m)")
    for c, title in enumerate(["HF"] + [f"|HF $-$ {label}|" for _, label, *_ in MODELS]):
        ax[0, c].set_title(title)
        ax[-1, c].set_xlabel(r"$x$ (km)")
    fig.colorbar(im_ref, ax=ax[:, 0], location="bottom", shrink=0.9, aspect=30, label=labels[0])
    fig.colorbar(im_err, ax=ax[:, 1:], location="bottom", shrink=0.6, aspect=40, label=labels[1])
    style.save(fig, folder, f"fig_fields_{variable}")


def time(times, curves, folder, name="fig_time"):
    """Along time: (a) error on h, (b) front error, (c) integral A of the registered profile."""
    style.use()
    t = times / 60
    fig, ax = plt.subplots(1, 3, figsize=(style.WIDTH["double"], 58 * style.MM))
    for key, label, colour in (("podnn", "POD-NN", style.COLOURS["POD-NN"]),
                               ("ta_net", "TA, NN front", style.COLOURS["TA, NN front"]),
                               ("ta_mass", "TA, mass closure", style.COLOURS["TA, mass closure"])):
        e = curves[f"h_{key}"]
        ax[0].semilogy(t, [100 * np.median(v) for v in e], color=colour, label=label)
        ax[0].semilogy(t, [100 * np.percentile(v, 90) for v in e], color=colour, ls=":", lw=0.8)
        if key != "podnn":
            s = curves[f"s_{key}"]
            ax[1].semilogy(t, [np.median(v) for v in s], color=colour, label=label)
            ax[1].semilogy(t, [np.max(v) for v in s], color=colour, ls=":", lw=0.8)
    ax[2].plot(t, [np.median(v) for v in curves["A_true"]], color=style.COLOURS["HF"], lw=1.6,
               label="exact profile")
    ax[2].plot(t, [np.median(v) for v in curves["A_pred"]], color=style.COLOURS["TA, mass closure"],
               ls="--", label="predicted profile")
    ax[0].set(xlabel=r"$t$ (min)", ylabel=r"error on $h$ (%)")
    ax[1].set(xlabel=r"$t$ (min)", ylabel=r"front error (m)")
    ax[1].yaxis.set_major_formatter(ScalarFormatter())          # 5, 10, 20, 50 instead of 5x10^0
    ax[1].yaxis.set_minor_formatter(NullFormatter())
    low, high = ax[1].get_ylim()
    ax[1].set_yticks([t for t in (2, 5, 10, 20, 50, 100, 200, 500) if low <= t <= high])
    ax[1].set_ylim(low, high)
    ax[2].set(xlabel=r"$t$ (min)", ylabel=r"$A$ (m$^2$)")
    # one legend above the panels: the models, then the meaning of the line styles
    handles = [Line2D([], [], color=c) for c in (style.COLOURS["POD-NN"], style.COLOURS["TA, NN front"],
                                                  style.COLOURS["TA, mass closure"])]
    handles += [Line2D([], [], color="k"), Line2D([], [], color="k", ls=":", lw=0.8)]
    fig.legend(handles, ["POD-NN", "TA, NN front", "TA, mass closure", "median",
                         "90th percentile (a), maximum (b)"], loc="outside upper center", ncol=5)
    ax[2].legend(loc="lower right")
    for a in ax:
        a.set_xlim(0, t[-1])
    style.label_panels(ax)
    style.save(fig, folder, name)


def scarcity(runs, split, folder, name="fig_scarcity"):
    """Error on h against the number n of training scenarios (split 0, mean +/- std over the
    seeds), with the projection errors of the raw and dilated POD computed on the same n."""
    style.use()
    group = [r for r in runs if r["split"] == split]
    n_values = sorted({r["n_train"] for r in group})

    def stats(model):
        values = [[r["errors"][model]["h"] for r in group if r["n_train"] == n] for n in n_values]
        return np.array([100 * np.mean(v) for v in values]), np.array([100 * np.std(v) for v in values])

    fig, ax = plt.subplots(figsize=(style.WIDTH["single"], 68 * style.MM))
    for model, label, colour, marker in (
            ("POD-NN", "POD-NN", style.COLOURS["POD-NN"], "o"),
            ("TA-POD-NN (network front)", "TA, NN front", style.COLOURS["TA, NN front"], "s"),
            ("TA-POD-NN (mass closure)", "TA, mass closure", style.COLOURS["TA, mass closure"], "^")):
        m, s = stats(model)
        ax.errorbar(n_values, m, yerr=s, color=colour, marker=marker, capsize=1.5, label=label)
    for model, label, ls in (("raw POD projection", "raw POD projection", ":"),
                             ("TA projection", "dilated POD projection", "--")):
        ax.plot(n_values, stats(model)[0], color=style.GREY, ls=ls, label=label)
    ax.set(xscale="log", yscale="log", xlabel=r"training scenarios $n$", ylabel=r"error on $h$ (%)")
    ax.set_xticks(n_values, [str(n) for n in n_values])
    ax.minorticks_off()
    handles, labels = ax.get_legend_handles_labels()
    order = [2, 3, 4, 0, 1]                          # the three models, then the projections
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="outside upper center", ncol=2, fontsize=6.5)
    style.save(fig, folder, name)
