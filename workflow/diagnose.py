"""
Step 'diagnose': diagnostics of the mass closure (Section 6.3, table tab:closure).

For the runs of split 0 (every n, every network seed), on the test snapshots:
    volume residual eps_V after q = 0 ... 5 corrections, safeguards, closure applied to the
    exact registered profile, analytical V_in against the HF volume, truncation of the
    negative depths, worst snapshots (see tapodnn/analysis/diagnostics.py).
Results in results/<case>/diagnose/, summary on screen, and the LaTeX table of the paper
(n = all training scenarios, both cases) in results/tables/table_closure.tex.
"""
import glob
import json
import os

import numpy as np

from cases import RESULTS, ROM
from tapodnn.analysis.diagnostics import closure_diagnostics
from workflow.train import load_run, run_folder, run_name

CASE_NAMES = {"ramp": "Case A", "gaussian": "Case B", "mini": "mini"}


def folder(case):
    return os.path.join(RESULTS, case, "diagnose")


def run(case):
    os.makedirs(folder(case), exist_ok=True)
    split = ROM["split_seeds"][0]
    summary = {}
    for n in list(ROM["n_study"]) + [None]:
        for seed in ROM["network_seeds"]:
            name = run_name(split, n, seed)
            path = os.path.join(folder(case), name + ".json")
            if os.path.exists(path):
                with open(path) as f:
                    d = json.load(f)
            elif os.path.exists(os.path.join(run_folder(case, split, n, seed), "results.json")):
                data, grid, inflow_volume, nets = load_run(case, split, n, seed)
                d = closure_diagnostics(data, nets["ta"], grid, inflow_volume)
                d["n_train"] = int((data.labels == "train").sum())
                with open(path, "w") as f:
                    json.dump(d, f, indent=2)
            else:
                continue
            summary.setdefault(d["n_train"], []).append(d)
    print_summary(case, summary)
    paper_table()


def mean(ds, key):
    return float(np.mean([d[key] for d in ds]))


def print_summary(case, summary):
    print(f"\n===== closure diagnostics, {case} (split 0, mean over the network seeds) =====")
    print("   n | eps_V median q=0     q=1     q=3 | A<=0 bound stop | front > 1 km (% of snapshots)"
          " | exact profile: bias / max (m) | V_in - HF")
    for n, ds in sorted(summary.items()):
        above = 100 * np.mean([d["front_error_above_1km"] / d["snapshots"] for d in ds])
        print(f" {n:4d} |      {mean(ds, 'eps_V_median_q0'):.1e} {mean(ds, 'eps_V_median_q1'):.1e} "
              f"{mean(ds, 'eps_V_median_q3'):.1e} | {mean(ds, 'area_nonpositive'):4.1f} "
              f"{mean(ds, 'upper_bound'):5.1f} {mean(ds, 'stopped'):4.1f} | "
              f"{mean(ds, 'front_error_above_1km'):5.1f} ({above:.2f} %) | "
              f"{mean(ds, 'exact_profile_corrected_bias'):5.1f} / "
              f"{mean(ds, 'exact_profile_corrected_max'):5.1f} | {100 * mean(ds, 'Vin_vs_HF_mean'):+.3f} %")
    n_min = min(summary)
    print(f"\n  truncation of the negative depths (n = {n_min}):")
    for key in summary[n_min][0]:
        if key.startswith("truncation["):
            t = [d[key] for d in summary[n_min]]
            print(f"    {key[11:-1]:28s} h = {100 * np.mean([x['h'] for x in t]):.2f} %, "
                  f"volume = {100 * np.mean([x['mass'] for x in t]):.3f} %")
    print(f"  worst snapshots (n = {n_min}, first seed):")
    for w in summary[n_min][0]["worst"][:3]:
        print(f"    scenario {w['scenario']}, t = {w['t_min']:.0f} min: front {w['front_true'] / 1000:.2f} km, "
              f"closure {w['front_closure'] / 1000:.2f} km, closure on the exact profile "
              f"{w['front_exact_profile'] / 1000:.2f} km, A = {w['A']:.0f} m2")


def sci(x):
    """1.7\\times10^{-5}"""
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def paper_table():
    """table_closure.tex: n = all training scenarios, every case already diagnosed."""
    columns = {}
    for case in ("ramp", "gaussian"):
        ds = []
        for path in glob.glob(os.path.join(folder(case), "split*_nall_seed*.json")):
            with open(path) as f:
                ds.append(json.load(f))
        if ds:
            columns[case] = ds
    if not columns:
        return
    rows = [("median $\\varepsilon_V$, continuous estimate ($q=0$)", lambda ds: sci(mean(ds, "eps_V_median_q0"))),
            ("median $\\varepsilon_V$, $q=1$", lambda ds: sci(mean(ds, "eps_V_median_q1"))),
            ("median $\\varepsilon_V$, $q=3$", lambda ds: sci(mean(ds, "eps_V_median_q3"))),
            ("snapshots with $A\\le0$, front at $L_x$, or stopped iteration",
             lambda ds: f"{sum(d['area_nonpositive'] + d['upper_bound'] + d['stopped'] for d in ds)}"),
            ("closure on the exact profile: bias / max front error (m)",
             lambda ds: f"${mean(ds, 'exact_profile_corrected_bias'):.1f}$ / "
                        f"${mean(ds, 'exact_profile_corrected_max'):.1f}$"),
            ("analytical inflow volume minus HF volume (relative)",
             lambda ds: f"${100 * mean(ds, 'Vin_vs_HF_mean'):+.3f}\\,\\%$")]
    lines = [r"\begin{tabular}{l" + "c" * len(columns) + "}", r"\toprule",
             " & " + " & ".join(CASE_NAMES[c] for c in columns) + r"\\", r"\midrule"]
    lines += [label + " & " + " & ".join(f(ds) for ds in columns.values()) + r"\\" for label, f in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = os.path.join(RESULTS, "tables")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "table_closure.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  LaTeX table: {os.path.join(out, 'table_closure.tex')}")
