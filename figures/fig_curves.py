"""
Figure of the appendix: learning curves (mean-squared error on the scaled outputs) of the
three networks of the run shown, training loss per epoch and validation loss every 10 epochs.
"""
import matplotlib.pyplot as plt
import numpy as np

from . import style


def plot(histories, folder, name="fig_curves"):
    style.use()
    fig, ax = plt.subplots(1, len(histories), figsize=(style.WIDTH["double"], 55 * style.MM))
    for a, (label, h) in zip(ax, histories):
        a.semilogy(h["epoch"], h["train"], color=style.BLUE, lw=0.7, label="training")
        a.semilogy(h["val_epoch"], h["val"], color=style.VERMILLION, lw=0.9, label="validation")
        best = int(np.argmin(h["val"]))
        a.plot(h["val_epoch"][best], h["val"][best], "o", color="k", ms=3, label="weights kept")
        a.set(xlabel="epoch", xlim=(0, 1.03 * h["epoch"][-1]))      # margin: the last point visible
        a.text(0.97, 0.95, label, transform=a.transAxes, ha="right", va="top")
    ax[0].set_ylabel("loss (scaled MSE)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    style.label_panels(ax)
    style.save(fig, folder, name)
