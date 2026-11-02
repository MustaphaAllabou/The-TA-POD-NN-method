"""
Step 'train': the networks of the reduced models, and their errors on the test scenarios.

Runs (one folder each in results/<case>/train/):
    split<k>_nall_seed<s>   all 280 training scenarios: 3 splits x 3 network seeds
                            POD-NN, TA-POD-NN (N_rb = 40) and TA-POD-NN (N_rb = 20)
    split0_n<n>_seed<s>     data-scarcity study: n = 10, 20, 40, 80 training scenarios
                            (POD recomputed on these n scenarios, in pod_split0_n<n>/)

Files of one run:
    podnn_a.pt              network (t, mu) -> raw POD coefficients
    ta_a_Nrb40.pt           network (t, mu) -> dilated POD coefficients
    ta_front.pt             network (t, mu) -> front position (variant "NN front")
    ta_a_Nrb20.pt           first stage of the error-aware ablation (n = all only; step 'ea')
    results.json            errors on the test scenarios

A run with a results.json is already done: it is read, not trained again.
"""
import json
import os
import time

import numpy as np

from cases import CASES, RESULTS, ROM, grid_of, make_hydrograph
from tapodnn.closure import mass_closure
from tapodnn.data import Dataset
from tapodnn.metrics import ErrorAccumulator
from tapodnn.network import Regressor
from tapodnn.rom import (physical_fields, podnn_predict, reference_fields, train_coefficients,
                         train_front)
from workflow.reduce import folder as reduce_folder
from workflow.reduce import split_scenarios


def all_runs():
    """(split, n, seed) of every run; n = None means all the training scenarios."""
    runs = [(split, None, seed) for split in ROM["split_seeds"] for seed in ROM["network_seeds"]]
    runs += [(ROM["split_seeds"][0], n, seed) for n in ROM["n_study"] for seed in ROM["network_seeds"]]
    return runs


def run_name(split, n, seed):
    return f"split{split}_n{n or 'all'}_seed{seed}"


def run_folder(case, split, n, seed):
    return os.path.join(RESULTS, case, "train", run_name(split, n, seed))


def setup(case, split, n):
    """Data of one run, mesh, and the function giving V_in(t; mu) of some snapshots."""
    n_scenarios = len(np.load(os.path.join(reduce_folder(case), "snapshots_info.npz"))["parameters"])
    labels = split_scenarios(n_scenarios, split, n)
    pod_folder = None if n is None else os.path.join(RESULTS, case, "train", f"pod_split{split}_n{n}")
    data = Dataset(reduce_folder(case), split, labels, ROM["Nrb_max"], pod_folder, ROM["pod_method"])

    def inflow_volume(rows):
        return np.array([make_hydrograph(case, data.q_max[r], data.time_scale[r]).volume(data.t[r])
                         for r in rows])
    return data, grid_of(case), inflow_volume


# ==============================================================================
def train_run(case, split, n, seed, folder=None):
    """Train the networks of one run, save them, then compute the errors on the test set.
    folder: where to save (default: the folder of the run in results/<case>/train)."""
    start = time.time()
    folder = folder or run_folder(case, split, n, seed)
    os.makedirs(folder, exist_ok=True)
    data, grid, inflow_volume = setup(case, split, n)
    settings = dict(ROM["network"], seed=seed)
    Nrb, Nrb_ea = ROM["Nrb"], ROM["Nrb_ea"]

    # ---------------- training
    nets = {"podnn": train_coefficients(data, "raw", Nrb, settings, f"POD-NN a (Nrb={Nrb})"),
            "ta": train_coefficients(data, "dilated", Nrb, settings, f"TA a (Nrb={Nrb})"),
            "front": train_front(data, dict(ROM["front_network"], seed=seed))}
    nets["podnn"].save(os.path.join(folder, "podnn_a.pt"), Nrb=Nrb)
    nets["ta"].save(os.path.join(folder, f"ta_a_Nrb{Nrb}.pt"), Nrb=Nrb)
    nets["front"].save(os.path.join(folder, "ta_front.pt"))
    if n is None:                   # first stage of the error-aware ablation (see the step 'ea')
        nets["ta_ea"] = train_coefficients(data, "dilated", Nrb_ea, settings, f"TA a (Nrb={Nrb_ea})")
        nets["ta_ea"].save(os.path.join(folder, f"ta_a_Nrb{Nrb_ea}.pt"), Nrb=Nrb_ea)

    # ---------------- errors on the test scenarios
    results = test_errors(data, grid, inflow_volume, nets)
    n_train = int((data.labels == "train").sum())
    with open(os.path.join(folder, "results.json"), "w") as f:
        json.dump(dict(case=case, split=split, n_train=n_train, seed=seed, Nrb=Nrb,
                       minutes=(time.time() - start) / 60, errors=results), f, indent=2)
    print_errors(results)
    print(f"    done in {(time.time() - start) / 60:.1f} min")


def test_errors(data, grid, inflow_volume, nets):
    """Errors of the reduced models, and of reference cases (exact coefficients or exact front)."""
    Nrb, Nrb_ea = ROM["Nrb"], ROM["Nrb_ea"]
    errors = ErrorAccumulator(grid)
    for _, rows in data.test_scenarios():
        true, front = data.fields(rows), data.front[rows]
        V_in = inflow_volume(rows)
        errors.add_norm(true)

        W_exact_a = reference_fields(data, data.a["dilated"][rows, :Nrb])         # exact coefficients
        W_pred = reference_fields(data, nets["ta"].predict(data.X[rows]))         # predicted coefficients
        front_net = nets["front"].predict(data.X[rows])[:, 0]
        front_mass = mass_closure(W_pred[:, 0], V_in, grid)

        # reference errors: exact coefficients and / or exact front
        raw_projection = data.pod["raw"].reconstruct(data.a["raw"][rows, :Nrb]).reshape(true.shape)
        errors.add("raw POD projection", true, raw_projection, front)
        errors.add("TA projection", true, physical_fields(W_exact_a, front, grid), front, front)
        errors.add("TA predicted a, exact front", true, physical_fields(W_pred, front, grid), front, front)
        errors.add("TA exact a, network front", true, physical_fields(W_exact_a, front_net, grid),
                   front, front_net)
        # the reduced models
        errors.add("POD-NN", true, podnn_predict(data, nets["podnn"], rows), front)
        errors.add("TA-POD-NN (network front)", true, physical_fields(W_pred, front_net, grid),
                   front, front_net)
        errors.add("TA-POD-NN (mass closure)", true, physical_fields(W_pred, front_mass, grid),
                   front, front_mass)
        # TA-POD-NN with N_rb = 20 (first stage of the error-aware ablation, step 'ea')
        if "ta_ea" in nets:
            W1 = reference_fields(data, nets["ta_ea"].predict(data.X[rows]))
            f1 = mass_closure(W1[:, 0], V_in, grid)
            errors.add(f"TA Nrb={Nrb_ea} (mass closure)", true, physical_fields(W1, f1, grid), front, f1)
    return errors.results()


def print_errors(results):
    print(f"    {'':42s} {'h':>7s} {'hu':>7s} {'front':>9s} {'max':>8s} {'mass':>8s}")
    for name, r in results.items():
        print(f"    {name:42s} {100 * r['h']:6.2f}% {100 * r['hu']:6.2f}% {r['front_mean']:7.1f} m "
              f"{r['front_max']:6.0f} m {100 * r['mass']:6.3f}%")


# ==============================================================================
def load_run(case, split, n, seed, device="cpu"):
    """Data, mesh, V_in and the trained networks of one run (for the steps that follow)."""
    data, grid, inflow_volume = setup(case, split, n)
    folder = run_folder(case, split, n, seed)
    nets = {"podnn": Regressor.load(os.path.join(folder, "podnn_a.pt"), device),
            "ta": Regressor.load(os.path.join(folder, f"ta_a_Nrb{ROM['Nrb']}.pt"), device),
            "front": Regressor.load(os.path.join(folder, "ta_front.pt"), device)}
    if n is None and os.path.exists(os.path.join(folder, f"ta_a_Nrb{ROM['Nrb_ea']}.pt")):
        nets["ta_ea"] = Regressor.load(os.path.join(folder, f"ta_a_Nrb{ROM['Nrb_ea']}.pt"), device)
    return data, grid, inflow_volume, nets


def run(case, max_runs=None):
    """Train the runs not done yet (all of them by default; max_runs: only the first ones)."""
    runs = all_runs()[:max_runs]
    done = 0
    for k, (split, n, seed) in enumerate(runs):
        name = run_name(split, n, seed)
        path = os.path.join(run_folder(case, split, n, seed), "results.json")
        if os.path.exists(path):
            with open(path) as f:
                e = json.load(f)["errors"]
            print(f"[{k + 1:2d}/{len(runs)}] {name:22s} already done | h: POD-NN "
                  f"{100 * e['POD-NN']['h']:5.2f} %, TA (NN front) "
                  f"{100 * e['TA-POD-NN (network front)']['h']:5.2f} %, TA (closure) "
                  f"{100 * e['TA-POD-NN (mass closure)']['h']:5.2f} %")
            done += 1
            continue
        print(f"[{k + 1:2d}/{len(runs)}] {name}: training")
        train_run(case, split, n, seed)
    print(f"{done} runs read, {len(runs) - done} trained.")
