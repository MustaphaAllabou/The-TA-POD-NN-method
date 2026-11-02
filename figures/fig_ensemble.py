"""
Figure of Section 6.7: ensemble flood forecast with the TA-POD-NN.
    (a) inflow hydrographs of the ensemble (a sample) and central forecast;
    (b) front position: median and 5-95 % band of the TA-POD-NN ensemble, and the same
        statistics of the members also computed with the HF solver (dashed);
    (c) probability that the water has reached the observation point by time t;
    (d) probability of each cell being flooded (h > 5 cm) during the event (whole TA-POD-NN
        ensemble), with the 50 % contours of the TA-POD-NN (solid) and of the HF solver
        (dashed) computed on the same members.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from cases import make_hydrograph
from . import style


def plot(case, p, parameters, centre, times, fronts, hf_fronts, arrival, hf_arrival, x_obs,
         probability, rom_probability_common, hf_probability, grid, folder, name="fig_ensemble"):
    """probability: whole TA-POD-NN ensemble (colours); rom_probability_common and
    hf_probability: the members computed by both models (50 % contours, same members)."""
    style.use()
    fig = plt.figure(figsize=(style.WIDTH["double"], 112 * style.MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.75])
    ax = [fig.add_subplot(gs[0, k]) for k in range(3)] + [fig.add_subplot(gs[1, :])]
    t = times / 60
    ts_symbol = {"tau": r"\tau", "t_peak": r"t_\mathrm{p}"}[p["time_scale_name"]]
    rom, hf = style.COLOURS["TA, mass closure"], style.COLOURS["HF"]

    # (a) hydrographs
    sample = np.random.default_rng(0).choice(len(parameters), min(200, len(parameters)), replace=False)
    for k in sample:
        ax[0].plot(t, make_hydrograph(case, *parameters[k]).discharge(times), color=style.GREY,
                   lw=0.3, alpha=0.4)
    ax[0].plot(t, make_hydrograph(case, *centre).discharge(times), color="k", lw=1.2)
    ax[0].text(0.97, 0.95, rf"central forecast: {centre[0]:.0f} m$^3$ s$^{{-1}}$, "
                           rf"${ts_symbol}$ = {centre[1] / 60:.0f} min",
               transform=ax[0].transAxes, ha="right", va="top", fontsize=6.5)
    ax[0].set(xlabel=r"$t$ (min)", ylabel=style.Q_LABEL, xlim=(0, t[-1]))

    # (b) front position
    q_rom = np.percentile(fronts, [5, 50, 95], axis=0) / 1000
    q_hf = np.percentile(hf_fronts, [5, 50, 95], axis=0) / 1000
    ax[1].fill_between(t, q_rom[0], q_rom[2], color=rom, alpha=0.25, lw=0)
    ax[1].plot(t, q_rom[1], color=rom)
    for q, lw in ((q_hf[1], 1.0), (q_hf[0], 0.6), (q_hf[2], 0.6)):
        ax[1].plot(t, q, color=hf, ls="--", lw=lw)
    ax[1].axhline(x_obs / 1000, color="k", lw=0.5, ls=":")
    ax[1].set(xlabel=r"$t$ (min)", ylabel=r"front position $s_f$ (km)", xlim=(0, t[-1]), ylim=(0, None))

    # (c) arrival time at the observation point (cumulative probability)
    for values, colour, ls, n in ((arrival, rom, "-", len(arrival)), (hf_arrival, hf, "--", len(hf_arrival))):
        finite = np.sort(values[np.isfinite(values)]) / 60
        ax[2].step(np.r_[0, finite, t[-1]], np.r_[0, np.arange(1, len(finite) + 1) / n, len(finite) / n],
                   where="post", color=colour, ls=ls)
    ax[2].set(xlabel=r"$t$ (min)", ylabel=rf"P(water at $x$ = {x_obs / 1000:.0f} km)",
              xlim=(0, t[-1]), ylim=(0, 1.02))

    # (d) probability of being flooded during the event
    x_edges = np.arange(grid.nx + 1) * grid.dx / 1000
    y_edges = np.arange(grid.ny + 1) * grid.dy
    image = ax[3].pcolormesh(x_edges, y_edges, probability, cmap="Blues", vmin=0, vmax=1,
                             shading="flat", rasterized=True)
    X, Y = np.meshgrid(grid.x / 1000, (np.arange(grid.ny) + 0.5) * grid.dy)
    ax[3].contour(X, Y, rom_probability_common, levels=[0.5], colors=[rom], linewidths=1.0)
    ax[3].contour(X, Y, hf_probability, levels=[0.5], colors=[hf], linewidths=0.9, linestyles="--")
    ax[3].axvline(x_obs / 1000, color="k", lw=0.5, ls=":")
    ax[3].set(xlabel=r"$x$ (km)", ylabel=r"$y$ (m)", yticks=[0, 150, 300])
    ax[3].grid(False)
    fig.colorbar(image, ax=ax[3], pad=0.01, fraction=0.03, label="P(flooded)")

    fig.legend([Line2D([], [], color=rom), Line2D([], [], color=hf, ls="--"),
                Line2D([], [], color=style.GREY, lw=0.6)],
               [f"TA-POD-NN ({len(fronts):,} members)".replace(",", "\u2009"),
                f"HF solver ({len(hf_fronts)} members)", "sampled hydrographs"],
               loc="outside upper center", ncol=3)
    style.label_panels(ax)
    style.save(fig, folder, name)
