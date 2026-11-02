"""
Figure: scenario-wise split in the parameter space (split 0), and the test scenario
shown in the figures of the paper.
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from . import style
from .fig_snapshots import pad

SETS = (("train", "training", style.BLUE, "o"),
        ("val", "validation", style.ORANGE, "s"),
        ("test", "test", style.VERMILLION, "^"))


def plot(p, parameters, split, folder, name="fig_split"):
    style.use()
    labels, demo = split["labels"], split["demo"]
    fig, ax = plt.subplots(figsize=(style.WIDTH["single"], 72 * style.MM))
    for key, text, colour, marker in SETS:
        sel = labels == key
        ax.scatter(parameters[sel, 0], parameters[sel, 1] / 60, s=7, color=colour, marker=marker,
                   linewidths=0, label=f"{text} ({sel.sum()})")
    ax.scatter(parameters[demo, 0], parameters[demo, 1] / 60, marker="*", s=70, color="k",
               linewidths=0, label="scenario shown", zorder=3)
    ax.set(xlabel=style.QMAX_LABEL, ylabel=style.TIME_SCALE_LABEL[p["time_scale_name"]],
           xlim=pad(p["q_max_range"]), ylim=pad([v / 60 for v in p["time_scale_range"]]))
    ax.xaxis.set_major_locator(MultipleLocator(500))
    fig.legend(loc="outside upper center", ncol=2, handletextpad=0.3, columnspacing=1.0)
    style.save(fig, folder, name)
