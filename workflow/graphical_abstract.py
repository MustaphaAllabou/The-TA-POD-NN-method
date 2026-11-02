"""
Step 'graphical': graphical abstract of the paper, from the scenario shown in case A
(registration) and the ensemble forecast of case B (step 'ensemble' run first).

    python main.py gaussian graphical     -> results/figures/graphical_abstract.png
"""
import os

import numpy as np

from cases import ENSEMBLE, RESULTS, grid_of
from figures import fig_graphical_abstract
from workflow.registration_figure import profiles


def run(case):
    profile_case = "ramp" if case in ("ramp", "gaussian") else case
    ensemble_case = "gaussian" if case in ("ramp", "gaussian") else case
    path = os.path.join(RESULTS, ensemble_case, "ensemble", "ensemble.npz")
    ensemble = None
    if os.path.exists(path):
        d = np.load(path)
        ensemble = (grid_of(ensemble_case), d["flooded_probability"], len(d["parameters"]))
    else:
        print(f"  no ensemble in {path}: run the step 'ensemble' of {ensemble_case} first")
    fig_graphical_abstract.plot(profiles(profile_case), ensemble, os.path.join(RESULTS, "figures"))
