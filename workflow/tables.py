"""
Step 'tables': the tables of the paper, read from the files written by 'train' and 'ea'
(nothing is recomputed).

    main          all training scenarios, 3 splits x 3 network seeds: POD-NN and TA-POD-NN
    scarcity      split 0, n = 10, 20, 40, 80 and all training scenarios, 3 seeds each
    decomposition split 0: projection, predicted coefficients, predicted front, total
    ablation      error-aware correction at equal rank (TA 20, TA 40, TA-EA 20 + 20)

Each table is written for one case as CSV (all numbers) in results/<case>/tables/, and,
for all the cases already trained, as a LaTeX table ready for the paper in results/tables/.
"""
import glob
import json
import os

import numpy as np

from cases import CASES, RESULTS, ROM

POD_NN = "POD-NN"
TA_NET = "TA-POD-NN (network front)"
TA_MASS = "TA-POD-NN (mass closure)"
TA_PROJ = "TA projection"
TA_A = "TA predicted a, exact front"
TA_S = "TA exact a, network front"
TA_20 = f"TA Nrb={ROM['Nrb_ea']}"
TA_EA = f"TA-EA proj {ROM['Nrb_ea']}+{ROM['Ner']}"     # error-aware, errors scaled by variable

CASE_NAMES = {"ramp": "A", "gaussian": "B", "mini": "mini"}
NAMES = {POD_NN: "POD-NN", TA_NET: "TA-POD-NN, NN front", TA_MASS: "TA-POD-NN, mass closure",
         TA_20: r"TA-POD-NN, $N_{rb}=20$", TA_EA: r"TA-EA-POD-NN, $20+20$"}

# measure -> (scale, digits, LaTeX header)
MEASURES = {"h": (100, 3, r"$h$ (\%)"), "hu": (100, 3, r"$hu$ (\%)"),
            "front_mean": (1, 1, r"front, mean (m)"), "front_max": (1, 0, r"front, max (m)"),
            "mass": (100, 3, r"volume (\%)"), "negative": (100, 3, r"$h<-1$\,cm (\%)")}


def load_runs(case):
    """All the runs of a case: one dictionary per folder of results/<case>/train."""
    runs = []
    for path in sorted(glob.glob(os.path.join(RESULTS, case, "train", "split*", "results.json"))):
        with open(path) as f:
            r = json.load(f)
        r["all"] = "_nall_" in os.path.basename(os.path.dirname(path))
        ea = os.path.join(os.path.dirname(path), "results_ea.json")
        if os.path.exists(ea):                                   # error-aware ablation
            with open(ea) as f:
                r["errors"].update(json.load(f)["errors"])
        runs.append(r)
    return runs


def stats(runs, model, measure):
    """Mean and standard deviation over the runs (None if the model is missing)."""
    values = [r["errors"][model][measure] for r in runs if model in r["errors"]]
    return (float(np.mean(values)), float(np.std(values)), len(values)) if values else None


def significant(x, digits=2):
    """x with `digits` significant digits, in LaTeX (2.4\\times10^{-4} for small numbers)."""
    if x == 0:
        return "0"
    text = f"{x:.{digits}g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        return f"{mantissa}\\times10^{{{int(exponent)}}}"
    return text


def pm(s, measure):
    """'$mean \\pm std$' with the scale and digits of the measure; the fraction of negative
    depths, which spans several orders of magnitude, with 2 significant digits."""
    if not s:
        return "--"
    scale, digits, _ = MEASURES[measure]
    if measure == "negative":
        mean, std = scale * s[0], scale * s[1]
        if 0 < mean < 1e-3:                       # same power of ten: (2.4 \\pm 0.4) 10^{-4}
            exponent = int(np.floor(np.log10(mean)))
            return (f"$({mean / 10 ** exponent:.1f}\\pm{std / 10 ** exponent:.1f})"
                    f"\\times10^{{{exponent}}}$")
        return f"${significant(mean)}\\pm{significant(std, 1)}$"
    return f"${scale * s[0]:.{digits}f}\\pm{scale * s[1]:.{digits}f}$"


# ==============================================================================
def case_tables(case):
    """All the numbers of one case (written as CSV)."""
    runs = load_runs(case)
    full = [r for r in runs if r["all"]]
    split0 = [r for r in runs if r["split"] == ROM["split_seeds"][0]]
    groups = sorted({r["n_train"] for r in split0})
    out = os.path.join(RESULTS, case, "tables")
    os.makedirs(out, exist_ok=True)
    tables = {"main": [(model, m, stats(full, model, m)) for model in (POD_NN, TA_NET, TA_MASS)
                       for m in MEASURES],
              "ablation": [(model, m, stats(full, model, m))
                           for model in (TA_20, TA_MASS, TA_EA) for m in MEASURES],
              "scarcity": [(n, model, m, stats([r for r in split0 if r["n_train"] == n], model, m))
                           for n in groups for model in (POD_NN, TA_NET, TA_MASS)
                           for m in ("h", "front_max")],
              "decomposition": [(n, model, "h", stats([r for r in split0 if r["n_train"] == n],
                                                      model, "h"))
                                for n in groups for model in (TA_PROJ, TA_A, TA_S, TA_NET)]}
    for name, rows in tables.items():
        with open(os.path.join(out, f"table_{name}.csv"), "w") as f:
            f.write("group,model,measure,mean,std,runs\n" if name in ("scarcity", "decomposition")
                    else "model,measure,mean,std,runs\n")
            for row in rows:
                *keys, s = row
                f.write(",".join(str(k) for k in keys) + "," +
                        (f"{s[0]},{s[1]},{s[2]}" if s else ",,0") + "\n")
    print(f"  {case}: {len(runs)} runs ({len(full)} with all the training scenarios), "
          f"CSV tables in {out}")
    return dict(full=full, split0=split0, groups=groups)


def latex_table(rows, header, columns, caption, label):
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{columns}}}", r"\toprule", " & ".join(header) + r"\\", r"\midrule"]
    for row in rows:
        lines.append(r"\midrule" if row == "midrule" else " & ".join(row) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


N_RUNS = "3 splits $\\times$ 3 network seeds"


def rows_by_case(data, make_rows):
    """Rows of all the cases, separated by a rule; make_rows(case, d) -> list of rows."""
    rows = []
    for k, (case, d) in enumerate(data.items()):
        if k:
            rows.append("midrule")
        for i, row in enumerate(make_rows(case, d)):
            rows.append([CASE_NAMES[case] if i == 0 else ""] + row)
    return rows


def table_main(data):
    measures = list(MEASURES)
    rows = rows_by_case(data, lambda case, d: [
        [NAMES[model]] + [pm(stats(d["full"], model, m), m) for m in measures]
        for model in (POD_NN, TA_NET, TA_MASS)])
    return latex_table(rows, ["Case", "Model"] + [MEASURES[m][2] for m in measures], "ll" + "c" * 6,
                       f"Errors on the test scenarios with $N_{{rb}}=40$ (mean $\\pm$ standard "
                       f"deviation over {N_RUNS}).", "tab:main")


def table_ablation(data):
    measures = ["h", "hu", "front_mean", "mass"]
    models = ((TA_20, NAMES[TA_20]), (TA_MASS, r"TA-POD-NN, $N_{rb}=40$"), (TA_EA, NAMES[TA_EA]))
    rows = rows_by_case(data, lambda case, d: [
        [name] + [pm(stats(d["full"], model, m), m) for m in measures] for model, name in models])
    return latex_table(rows, ["Case", "Model"] + [MEASURES[m][2] for m in measures], "ll" + "c" * 4,
                       "Error-aware correction at equal rank, all with the mass closure "
                       f"(mean $\\pm$ standard deviation over {N_RUNS}).", "tab:ablation")


def by_n(d, n):
    """Runs of split 0 with n training scenarios."""
    return [r for r in d["split0"] if r["n_train"] == n]


def table_scarcity(data):
    rows = rows_by_case(data, lambda case, d: [
        [str(n)] + [pm(stats(by_n(d, n), model, "h"), "h") for model in (POD_NN, TA_NET, TA_MASS)]
        + [pm(stats(by_n(d, n), model, "front_max"), "front_max") for model in (TA_NET, TA_MASS)]
        for n in d["groups"]])
    return latex_table(rows, ["Case", "$n$", r"POD-NN (\%)", r"TA, NN front (\%)",
                              r"TA, mass closure (\%)", "front max, NN (m)", "front max, mass (m)"],
                       "ll" + "c" * 5,
                       "Data scarcity (split 0): error on $h$ and largest front error for $n$ "
                       "training scenarios (mean $\\pm$ standard deviation over 3 network seeds).",
                       "tab:scarcity")


def table_decomposition(data):
    rows = rows_by_case(data, lambda case, d: [
        [str(n)] + [pm(stats(by_n(d, n), model, "h"), "h") for model in (TA_PROJ, TA_A, TA_S, TA_NET)]
        for n in d["groups"]])
    return latex_table(rows, ["Case", "$n$", "projection", r"predicted $\mathbf{w}_{rb}$",
                              "predicted front", "total"], "ll" + "c" * 4,
                       "Decomposition of the error on $h$ (\\%) of the TA-POD-NN with the NN front "
                       "(split 0).", "tab:decomposition")


def paper_tables(data):
    """LaTeX tables of the paper, with all the cases of `data` (case -> output of case_tables)."""
    out = os.path.join(RESULTS, "tables")
    os.makedirs(out, exist_ok=True)
    for name, make in (("main", table_main), ("ablation", table_ablation),
                       ("scarcity", table_scarcity), ("decomposition", table_decomposition)):
        with open(os.path.join(out, f"table_{name}.tex"), "w") as f:
            f.write(make(data))
    print(f"  LaTeX tables for the cases {', '.join(CASE_NAMES[c] for c in data)} in {out}")


def summary(case, d):
    print(f"\n===== {case} ({len(d['full'])} runs with all the training scenarios) =====")
    print(f"  {'':28s} {'h (%)':>15s} {'hu (%)':>15s} {'front (m)':>10s} {'max (m)':>8s} "
          f"{'volume (%)':>10s} {'h<-1cm (%)':>11s}")
    for model in (POD_NN, TA_NET, TA_MASS, TA_20, TA_EA):
        s = {m: stats(d["full"], model, m) for m in MEASURES}
        if s["h"] is None:
            continue
        print(f"  {NAMES[model].replace('$', '').replace('_{rb}', '_rb'):28s} "
              f"{100 * s['h'][0]:7.3f} +/- {100 * s['h'][1]:5.3f} "
              f"{100 * s['hu'][0]:7.3f} +/- {100 * s['hu'][1]:5.3f} {s['front_mean'][0]:10.1f} "
              f"{s['front_max'][0]:8.0f} {100 * s['mass'][0]:10.4f} {100 * s['negative'][0]:11.4f}")


def run(case):
    d = case_tables(case)
    summary(case, d)
    trained = [c for c in ("ramp", "gaussian", "mini")
               if glob.glob(os.path.join(RESULTS, c, "train", "split*", "results.json"))]
    paper = {c: (d if c == case else case_tables(c)) for c in trained if c != "mini" or case == "mini"}
    paper_tables(paper)
