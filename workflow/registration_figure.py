"""
Step 'registration': figure of Section 4 (physical and registered depth profiles), for the
scenario shown in the paper (the star of fig_split), at four times between the first
snapshots and the end of the event, along the centre line of the main channel.

    python main.py ramp registration      figure of case A alone (results/ramp/figures)
The figure of the paper, with both cases (one row each), is written in results/figures/
as soon as both cases have been reduced.
"""
import os

import numpy as np

from cases import RESULTS, ROM, grid_of
from figures import fig_registration
from tapodnn.registration import to_reference
from workflow.reduce import folder as reduce_folder
from workflow.snapshots import scenario_file

LABELS = {"ramp": "Case A", "gaussian": "Case B", "mini": "mini"}


def profiles(case, n_times=4):
    """(label, x, xi, times, fronts, physical profiles, registered profiles) of one case."""
    grid = grid_of(case)
    demo = int(np.load(os.path.join(reduce_folder(case), f"split_{ROM['split_seeds'][0]}",
                                    "reduce.npz"))["demo"])
    with np.load(scenario_file(case, demo)) as d:
        t, front, h = d["t"], d["front"], d["h"].astype(float)
    valid = np.flatnonzero(front >= ROM["s_min"])
    picks = valid[np.linspace(len(valid) // 6, len(valid) - 1, n_times).astype(int)]
    row = grid.ny // 2
    print(f"  {case}, scenario {demo}: times {', '.join(f'{t[i] / 60:.0f}' for i in picks)} min, "
          f"fronts {', '.join(f'{front[i] / 1000:.1f}' for i in picks)} km")
    return (LABELS[case], grid.x, grid.xi, t[picks], front[picks],
            [h[i, row] for i in picks], [to_reference(h[i], front[i], grid)[row] for i in picks])


def run(case):
    fig_registration.plot([profiles(case)], os.path.join(RESULTS, case, "figures"))
    both = [c for c in ("ramp", "gaussian")
            if os.path.exists(os.path.join(reduce_folder(c), f"split_{ROM['split_seeds'][0]}",
                                           "reduce.npz"))]
    if len(both) == 2:
        fig_registration.plot([profiles(c) for c in both], os.path.join(RESULTS, "figures"))
