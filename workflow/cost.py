"""
Step 'cost': online cost on ONE core (Section 6.6, table tab:cost), for the scenario shown
in the paper (split 0, all training scenarios, network seed 0).

Run it with one thread for NumPy too, so that the comparison with the solver is fair:
    OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python main.py ramp cost

Times (median of repeated calls after one warm-up call):
    HF solver for the whole event; TA-POD-NN with mass closure for all the snapshots of the
    event (per snapshot) and for one isolated snapshot; POD-NN for all the snapshots.
Speed-up for an isolated query: the solver needs on average the mean instant / duration of
the event to reach a given time.
"""
import json
import os
import time

import numpy as np

from cases import CASES, RESULTS, ROM, make_hydrograph, make_solver
from tapodnn.closure import mass_closure
from tapodnn.rom import physical_fields, podnn_predict, reference_fields
from workflow.reduce import folder as reduce_folder
from workflow.train import load_run

CASE_NAMES = {"ramp": "Case A", "gaussian": "Case B", "mini": "mini"}


def timing(function, repetitions):
    """Median duration of a function over several calls, after one warm-up call [s]."""
    function()
    durations = []
    for _ in range(repetitions):
        start = time.perf_counter()
        function()
        durations.append(time.perf_counter() - start)
    return float(np.median(durations))


def run(case):
    try:
        import torch
        torch.set_num_threads(1)                    # one core, as the solver
    except ImportError:
        pass
    p = CASES[case]
    split, seed = ROM["split_seeds"][0], ROM["network_seeds"][0]
    demo = int(np.load(os.path.join(reduce_folder(case), f"split_{split}", "reduce.npz"))["demo"])
    data, grid, inflow_volume, nets = load_run(case, split, None, seed)
    rows = np.flatnonzero((data.scenario == demo) & data.valid)

    start = time.perf_counter()
    make_solver(case).run(make_hydrograph(case, data.q_max[rows[0]], data.time_scale[rows[0]]),
                          p["t_end"], p["dt_output"])
    t_hf = time.perf_counter() - start

    def ta_mass(r):
        W = reference_fields(data, nets["ta"].predict(data.X[r]))
        return physical_fields(W, mass_closure(W[:, 0], inflow_volume(r), grid), grid)

    t_ta = timing(lambda: ta_mass(rows), 5)
    t_podnn = timing(lambda: podnn_predict(data, nets["podnn"], rows), 5)
    one = rows[[len(rows) // 2]]
    t_query = timing(lambda: ta_mass(one), 20)
    mean_fraction = float(np.mean(data.t[rows]) / p["t_end"])
    result = dict(case=case, scenario=demo, snapshots=int(len(rows)), cells=p["nx"] * p["ny"],
                  N_h=3 * p["nx"] * p["ny"], hf_s=t_hf,
                  ta_per_snapshot_ms=1e3 * t_ta / len(rows), ta_query_ms=1e3 * t_query,
                  podnn_per_snapshot_ms=1e3 * t_podnn / len(rows),
                  speedup_trajectory=t_hf / t_ta, speedup_query=t_hf * mean_fraction / t_query)
    out = os.path.join(RESULTS, case, "cost")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "cost.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"  scenario {demo}, {len(rows)} snapshots, one core:")
    print(f"    HF solver, whole event        : {t_hf:.2f} s")
    print(f"    TA-POD-NN (mass closure)      : {result['ta_per_snapshot_ms']:.2f} ms per snapshot, "
          f"{result['ta_query_ms']:.2f} ms for an isolated query")
    print(f"    POD-NN                        : {result['podnn_per_snapshot_ms']:.2f} ms per snapshot")
    print(f"    speed-up: whole trajectory x {result['speedup_trajectory']:.0f}, "
          f"isolated query x {result['speedup_query']:.0f}")
    paper_table()


def paper_table():
    """table_cost.tex, with every case already measured."""
    results = {}
    for case in ("ramp", "gaussian"):
        path = os.path.join(RESULTS, case, "cost", "cost.json")
        if os.path.exists(path):
            with open(path) as f:
                results[case] = json.load(f)
    if not results:
        return
    rows = [("cells / $N_h$", lambda r: f"{r['cells']:,}".replace(",", "\\,") + " / "
             + f"{r['N_h']:,}".replace(",", "\\,")),
            ("HF solver, whole event (s)", lambda r: f"{r['hf_s']:.2f}"),
            ("TA-POD-NN, per snapshot, batched (ms)", lambda r: f"{r['ta_per_snapshot_ms']:.2f}"),
            ("TA-POD-NN, isolated query (ms)", lambda r: f"{r['ta_query_ms']:.2f}"),
            ("POD-NN, per snapshot, batched (ms)", lambda r: f"{r['podnn_per_snapshot_ms']:.2f}"),
            ("speed-up, whole trajectory", lambda r: f"{r['speedup_trajectory']:.0f}"),
            ("speed-up, isolated query", lambda r: f"{r['speedup_query']:,.0f}".replace(",", "\\,"))]
    lines = [r"\begin{tabular}{l" + "c" * len(results) + "}", r"\toprule",
             " & " + " & ".join(CASE_NAMES[c] for c in results) + r"\\", r"\midrule"]
    lines += [label + " & " + " & ".join(f(r) for r in results.values()) + r"\\" for label, f in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = os.path.join(RESULTS, "tables")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "table_cost.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  LaTeX table: {os.path.join(out, 'table_cost.tex')}")
