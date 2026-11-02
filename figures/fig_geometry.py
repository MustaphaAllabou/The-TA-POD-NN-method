"""
Figure: the compound channel.
    (a) plan view with the boundary conditions,
    (b) cross-section, (c) longitudinal profile of the bed.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MultipleLocator

from . import style


def plot(solver, p, folder, name="fig_geometry"):
    style.use()
    x_km, y = solver.x / 1000, solver.y
    y_edges = np.arange(p["ny"] + 1) * solver.dy
    x_edges = np.arange(p["nx"] + 1) * solver.dx / 1000
    c0, c1 = p["channel"]
    yc = 0.5 * (c0 + c1)

    fig = plt.figure(figsize=(style.WIDTH["double"], 95 * style.MM))
    grid = fig.add_gridspec(2, 2, height_ratios=[0.75, 1.0])

    # (a) plan view: main channel and floodplains
    ax = fig.add_subplot(grid[0, :])
    ax.pcolormesh(x_edges, y_edges, solver.channel_mask.astype(float), shading="flat",
                  cmap=ListedColormap([style.FLOODPLAIN, style.CHANNEL]), rasterized=True)
    for yb in (c0, c1):
        ax.axhline(yb, color="k", lw=0.5, ls="--")
    L = x_km[-1] + 0.5 * solver.dx / 1000
    # walls: thick lines (upstream boundary outside the main channel, and both banks)
    wall = dict(color="k", lw=2.5, solid_capstyle="butt", clip_on=False)
    ax.plot([0, L], [0, 0], **wall)
    ax.plot([0, L], [p["width"], p["width"]], **wall)
    ax.plot([0, 0], [0, c0], **wall)
    ax.plot([0, 0], [c1, p["width"]], **wall)
    ax.text(0.02 * L, p["width"] - 8, "wall", va="top")
    ax.text(0.02 * L, 8, "wall", va="bottom")
    # inflow and outflow
    ax.annotate("", xy=(0.065 * L, yc), xytext=(0.0, yc),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8))
    ax.text(0.07 * L, yc, r"inflow $Q_\mathrm{in}(t)$", ha="left", va="center")
    ax.annotate("", xy=(0.995 * L, yc), xytext=(0.93 * L, yc),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8))
    ax.text(0.925 * L, yc, "free outflow", ha="right", va="center")
    ax.text(0.5 * L, yc, f"main channel, $n$ = {p['manning_channel']}", ha="center", va="center")
    for y_text in (0.5 * c0, 0.5 * (c1 + p["width"])):
        ax.text(0.5 * L, y_text, f"floodplain, $n$ = {p['manning_floodplain']}", ha="center", va="center")
    ax.set(xlabel=r"$x$ (km)", ylabel=r"$y$ (m)", xlim=(0, L), ylim=(0, p["width"]),
           yticks=[0, c0, c1, p["width"]])
    ax.grid(False)

    # (b) cross-section, relative to the bed of the main channel
    ax_b = fig.add_subplot(grid[1, 0])
    z = solver.z[:, 0] - solver.z[:, 0].min()
    zs = np.r_[z, z[-1]]
    ax_b.fill_between(y_edges, -1.0, zs, step="post", color=style.FLOODPLAIN, lw=0)
    ax_b.step(y_edges, zs, where="post", color="k", lw=0.8)
    ax_b.annotate("", xy=(c0, -0.3), xytext=(c1, -0.3), arrowprops=dict(arrowstyle="<->", lw=0.6))
    ax_b.text(yc, -0.45, f"{c1 - c0:.0f} m", ha="center", va="top")
    ax_b.annotate("", xy=(c1 + 12, 0.0), xytext=(c1 + 12, p["bank_height"]),
                  arrowprops=dict(arrowstyle="<->", lw=0.6))
    ax_b.text(c1 + 17, 0.5 * p["bank_height"], f"{p['bank_height']:.0f} m", va="center")
    ax_b.set(xlabel=r"$y$ (m)", ylabel=r"$z - z_\mathrm{channel}$ (m)", xlim=(0, p["width"]),
             ylim=(-1.0, p["bank_height"] + 1.0))

    # (c) longitudinal profile
    ax_c = fig.add_subplot(grid[1, 1])
    ax_c.plot(x_km, solver.z[solver.front_row], color=style.BLUE, label="main channel")
    ax_c.plot(x_km, solver.z[0], color=style.ORANGE, ls="--", label="floodplains")
    ax_c.text(0.55, 0.62, f"slope $S_0$ = {p['bed_slope']:g}", transform=ax_c.transAxes)
    ax_c.set(xlabel=r"$x$ (km)", ylabel=r"$z$ (m)", xlim=(0, L))
    ax_c.legend(loc="upper right")

    for a in (ax, ax_c):
        a.xaxis.set_major_locator(MultipleLocator(5))       # 0, 5, 10, ... km
    style.label_panels([ax, ax_b, ax_c])
    style.save(fig, folder, name)
