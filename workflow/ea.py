"""
Step 'ea': error-aware ablation by projection errors (Allabou et al. 2024),
for the runs with all the training scenarios (3 splits x 3 network seeds).

For each run:
    the network of the TA-POD-NN with N_rb = 20 (ta_a_Nrb20.pt, trained by the step 'train')
    + error basis B_er (N_er = 20) from the projection errors of the training snapshots
    + a network for the coefficients b of the errors,
with the errors scaled by variable before their POD (the model of the paper).
Without the scaling (normalise=False, as in Allabou et al. 2024), the error basis would be the
dilated POD modes 21 ... 40, and the model would span the same space as a TA-POD-NN of rank 40;
add {"proj2024": False} to VARIANTS to compute it as well.

Files of a run: ea_proj_pod.npz, ea_proj_b.pt, results_ea.json.
A run with results_ea.json is read, not trained again.
"""
import json
import os

import numpy as np

from cases import ROM
from tapodnn.analysis.error_aware import (ea_predict, error_basis_overlap, fit_error_aware,
                                          load_error_aware, save_error_aware)
from tapodnn.closure import mass_closure
from tapodnn.metrics import ErrorAccumulator
from tapodnn.network import Regressor
from tapodnn.rom import physical_fields, reference_fields, train_coefficients
from workflow.train import all_runs, run_folder, run_name, setup

VARIANTS = {"proj": True}                              # name -> normalise the errors?


def ea_run(case, split, seed):
    folder = run_folder(case, split, None, seed)
    data, grid, inflow_volume = setup(case, split, None)
    settings = dict(ROM["network"], seed=seed)
    Nrb, Ner = ROM["Nrb_ea"], ROM["Ner"]

    # first stage: TA-POD-NN with Nrb = 20 (read if the step 'train' already trained it)
    path = os.path.join(folder, f"ta_a_Nrb{Nrb}.pt")
    if os.path.exists(path):
        net = Regressor.load(path)
    else:
        net = train_coefficients(data, "dilated", Nrb, settings, f"TA a (Nrb={Nrb})")
        net.save(path, Nrb=Nrb)

    # second stage: error basis and network of b, for each variant
    models, overlap = {}, {}
    for tag, normalise in VARIANTS.items():
        loaded = load_error_aware(folder, tag)
        if loaded is None:
            loaded = fit_error_aware(data, Nrb, Ner, settings, normalise, ROM["pod_method"])
            save_error_aware(folder, *loaded, tag)
        models[tag] = loaded
        overlap[tag] = error_basis_overlap(data, loaded[0], Nrb)

    # errors on the test scenarios
    errors = ErrorAccumulator(grid)
    for _, rows in data.test_scenarios():
        true, front, V_in = data.fields(rows), data.front[rows], inflow_volume(rows)
        errors.add_norm(true)
        W = reference_fields(data, net.predict(data.X[rows]))
        s = mass_closure(W[:, 0], V_in, grid)
        errors.add(f"TA Nrb={Nrb}", true, physical_fields(W, s, grid), front, s)
        for tag, (pod_e, b_net) in models.items():
            U, s = ea_predict(data, net, pod_e, b_net, rows, grid, V_in)
            errors.add(f"TA-EA {tag} {Nrb}+{Ner}", true, U, front, s)
    results = dict(case=case, split=split, seed=seed, Nrb=Nrb, Ner=Ner,
                   overlap_with_modes=overlap, errors=errors.results())
    with open(os.path.join(folder, "results_ea.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run(case):
    """All the runs, then the summary (mean +/- std over the 9 runs), with TA Nrb = 40 for reference."""
    rows = {}
    for split, n, seed in all_runs():
        if n is not None:
            continue
        name = run_name(split, n, seed)
        folder = run_folder(case, split, n, seed)
        path = os.path.join(folder, "results_ea.json")
        if os.path.exists(path):
            print(f"{name:22s} already done")
            with open(path) as f:
                r = json.load(f)
        else:
            print(f"{name:22s} error-aware ...")
            r = ea_run(case, split, seed)
        with open(os.path.join(folder, "results.json")) as f:
            r["errors"][f"TA Nrb={ROM['Nrb']}"] = json.load(f)["errors"]["TA-POD-NN (mass closure)"]
        for model, e in r["errors"].items():
            rows.setdefault(model, []).append(e)
        for tag, value in r["overlap_with_modes"].items():
            rows.setdefault(f"overlap {tag}", []).append(value)

    n_runs = len(rows[f"TA Nrb={ROM['Nrb']}"])
    print(f"\n===== {case}: error-aware ablation, mean +/- std over {n_runs} runs =====")
    print(f"  {'':24s} {'h (%)':>15s} {'hu (%)':>15s} {'front (m)':>11s} {'mass (%)':>9s}")
    for model, values in rows.items():
        if model.startswith("overlap"):
            continue
        h = 100 * np.array([v["h"] for v in values])
        hu = 100 * np.array([v["hu"] for v in values])
        print(f"  {model:24s} {h.mean():7.3f} +/- {h.std():5.3f} {hu.mean():7.3f} +/- {hu.std():5.3f} "
              f"{np.mean([v['front_mean'] for v in values]):11.1f} "
              f"{100 * np.mean([v['mass'] for v in values]):9.4f}")
    for tag in VARIANTS:
        v = np.array(rows[f"overlap {tag}"])
        print(f"  B_er ({tag}) shares {100 * v.mean():.1f} % of the subspace of the dilated modes "
              f"{ROM['Nrb_ea'] + 1}-{ROM['Nrb_ea'] + ROM['Ner']}")
