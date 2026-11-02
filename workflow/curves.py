"""
Step 'curves': learning curves of the networks (appendix).

The run shown in the paper (split 0, network seed 0, all training scenarios) is trained
again in results/<case>/curves/, this time recording the training and validation losses.
The training being deterministic, its errors must be EXACTLY those of the run of the step
'train': this is checked (reproducibility), then the curves are drawn.
    python main.py ramp curves        (about 20 minutes)
"""
import json
import os

from cases import RESULTS, ROM
from figures import fig_curves
from tapodnn.network import MLP
from workflow.train import run_folder, train_run

# labels in the notation of the paper: u_rb, w_rb (reduced coefficients), s_f (front)
NETWORKS = (("podnn_a.pt", "POD-NN, $\\mathbf{u}_{rb}$"),
            (f"ta_a_Nrb{ROM['Nrb']}.pt", "TA-POD-NN, $\\mathbf{w}_{rb}$"),
            ("ta_front.pt", "TA-POD-NN, $s_f$"))


def run(case):
    split, seed = ROM["split_seeds"][0], ROM["network_seeds"][0]
    folder = os.path.join(RESULTS, case, "curves")
    os.makedirs(folder, exist_ok=True)
    if not os.path.exists(os.path.join(folder, "results.json")):
        train_run(case, split, None, seed, folder)

    # reproducibility: same errors as the run of the step 'train'
    with open(os.path.join(folder, "results.json")) as f:
        new = json.load(f)["errors"]
    with open(os.path.join(run_folder(case, split, None, seed), "results.json")) as f:
        old = json.load(f)["errors"]
    same = all(new[k] == old[k] for k in old if k in new)
    print("  reproducibility: errors " + ("IDENTICAL to" if same else "DIFFERENT from")
          + " those of the step 'train'")

    histories = [(label, MLP.load(os.path.join(folder, name))[0].history) for name, label in NETWORKS]
    fig_curves.plot(histories, os.path.join(RESULTS, case, "figures"))
