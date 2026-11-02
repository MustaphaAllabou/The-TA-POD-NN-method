"""
Figure: compression of the raw POD and of the dilated POD.
    (a) singular values sigma_k / sigma_1 of the training snapshots (split 0);
        dotted lines and numbers: modes needed for 99.9 % of the energy (say it in the caption);
    (b) projection error on h on the test scenarios, in the physical space,
        mean over the splits (error bars: standard deviation).
The error of the registration alone (round trip x -> xi -> x, no POD) is printed by the
step 'reduce' and quoted in the text, not drawn.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import style

PODS = (("raw", "raw POD", style.VERMILLION, "o"),
        ("dilated", "dilated POD", style.BLUE, "s"))


def plot(splits, folder, name="fig_pod"):
    style.use()
    seeds = list(splits)
    first = splits[seeds[0]]
    fig, ax = plt.subplots(1, 2, figsize=(style.WIDTH["onehalf"], 58 * style.MM))

    for key, text, colour, marker in PODS:
        # (a) singular values
        e = first["energies"][key]
        k = np.arange(1, len(e) + 1)
        ax[0].semilogy(k, np.sqrt(e / e[0]), color=colour, label=text)
        n999 = first["n_modes"][key][1]
        if n999:
            ax[0].axvline(n999, color=colour, lw=0.6, ls=":")
            ax[0].text(n999 + 1.0, 0.97, f"{n999}", color=colour, fontsize=7, va="top",
                       transform=ax[0].get_xaxis_transform())
        # (b) projection error
        Nrb = first["Nrb_list"]
        e_h = 100 * np.array([splits[s]["error"][key][:, 0] for s in seeds])
        ax[1].errorbar(Nrb, e_h.mean(axis=0), yerr=e_h.std(axis=0), color=colour, marker=marker,
                       ms=3.5, capsize=1.5, label=text)

    ax[0].set(xlabel=r"mode $k$", ylabel=r"$\sigma_k / \sigma_1$", xlim=(0, len(e) + 1))
    ax[1].set(xscale="log", yscale="log", xlabel=r"dimension of the reduced basis $N_\mathrm{rb}$",
              ylabel=r"projection error on $h$ (%)")
    ax[1].set_xticks(Nrb, [str(n) for n in Nrb])
    ax[1].minorticks_off()
    # one legend for both panels, above them: no curve can be hidden
    # legend: line + marker only (the error bars of panel (b) are too small to need a key)
    handles = [Line2D([], [], color=c, marker=m, ms=3.5) for _, _, c, m in PODS]
    fig.legend(handles, [text for _, text, _, _ in PODS], loc="outside upper center", ncol=2)
    style.label_panels(ax)
    style.save(fig, folder, name)
