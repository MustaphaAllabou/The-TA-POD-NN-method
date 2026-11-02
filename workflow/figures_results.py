"""
Step 'figures': the figures of the results (Section 6), from the trained networks.

    fig_profiles      depth on the centre line of the main channel, scenario shown, 3 times:
                      high fidelity, POD-NN and TA-POD-NN (mass closure)
    fig_fields_h      maps of h (high fidelity) and of the absolute errors of POD-NN and
                      TA-POD-NN, same logarithmic scale (also fig_fields_hu, fig_fields_hv)
    fig_time          along time, all test scenarios: error on h, front error, and integral
                      A of the predicted and exact registered profiles (mass closure)
    fig_scarcity      (a) error on h against the number n of training scenarios,
                      (b) decomposition of the error of the TA-POD-NN with the NN front

Model shown: split 0, network seed 0, all training scenarios (as in the paper).
"""
import os

import numpy as np

from cases import RESULTS, ROM
from figures import fig_results
from tapodnn.closure import mass_closure
from tapodnn.rom import physical_fields, podnn_predict, reference_fields
from workflow.reduce import folder as reduce_folder
from workflow.tables import load_runs
from workflow.train import load_run


def predict(data, grid, inflow_volume, nets, rows):
    """High-fidelity fields and predictions (n, 3, ny, nx), fronts, registered depths."""
    true = data.fields(rows)
    W = reference_fields(data, nets["ta"].predict(data.X[rows]))
    s_mass = mass_closure(W[:, 0], inflow_volume(rows), grid)
    s_net = nets["front"].predict(data.X[rows])[:, 0]
    return dict(true=true, podnn=podnn_predict(data, nets["podnn"], rows),
                ta_mass=physical_fields(W, s_mass, grid), ta_net=physical_fields(W, s_net, grid),
                s_mass=s_mass, s_net=s_net, W_pred=W[:, 0], W_true=data.registered(rows)[:, 0])


def along_time(data, grid, inflow_volume, nets):
    """Per output time: errors of all the test snapshots (lists), and the integrals A."""
    test = data.rows("test")
    times = np.unique(data.t[test])
    keys = ("h_podnn", "h_ta_net", "h_ta_mass", "s_ta_net", "s_ta_mass", "A_pred", "A_true")
    out = {k: [[] for _ in times] for k in keys}
    for _, rows in data.test_scenarios():
        p = predict(data, grid, inflow_volume, nets, rows)
        h = p["true"][:, 0]
        for i, r in enumerate(rows):
            it = np.searchsorted(times, data.t[r])
            norm = np.linalg.norm(h[i])
            for name in ("podnn", "ta_net", "ta_mass"):
                out[f"h_{name}"][it].append(np.linalg.norm(p[name][i, 0] - h[i]) / norm)
            out["s_ta_net"][it].append(abs(p["s_net"][i] - data.front[r]))
            out["s_ta_mass"][it].append(abs(p["s_mass"][i] - data.front[r]))
            out["A_pred"][it].append(grid.dy * p["W_pred"][i].mean(-1).sum())
            out["A_true"][it].append(grid.dy * p["W_true"][i].mean(-1).sum())
    return times, out


def run(case):
    split, seed = ROM["split_seeds"][0], ROM["network_seeds"][0]
    folder = os.path.join(RESULTS, case, "figures")
    data, grid, inflow_volume, nets = load_run(case, split, None, seed)

    # scenario shown and three instants (from a quarter of the event to its end)
    demo = int(np.load(os.path.join(reduce_folder(case), f"split_{split}", "reduce.npz"))["demo"])
    rows = np.flatnonzero((data.scenario == demo) & data.valid)
    rows = rows[np.linspace(len(rows) // 4, len(rows) - 1, 3).astype(int)]
    p = predict(data, grid, inflow_volume, nets, rows)
    print(f"  scenario shown: {demo} (Q_max = {data.q_max[rows[0]]:.0f} m3/s, "
          f"time scale = {data.time_scale[rows[0]] / 60:.1f} min)")

    fig_results.profiles(grid, data.t[rows], data.front[rows], p, folder)
    for v, name in enumerate(("h", "hu", "hv")):
        fig_results.fields(grid, data.t[rows], data.front[rows], p, v, name, folder)
    times, curves = along_time(data, grid, inflow_volume, nets)
    fig_results.time(times, curves, folder)
    fig_results.scarcity(load_runs(case), split, folder)
