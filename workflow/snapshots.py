"""
Step 'snapshots': the high-fidelity simulations of all the scenarios (Section 4.5).

The two parameters of the hydrograph (Q_max and tau, or Q_max and t_peak) are drawn by
Latin hypercube sampling; one simulation per scenario, in parallel on all the cores.

Files in results/<case>/snapshots/:
    scenarios/scenario_000.npz ...  h, hu, hv (nt, ny, nx) float32, t, q_max, time_scale,
                                    q_in, q_out, front, mass_error
    parameters.npy                  (n, 2): [q_max, time_scale] of all scenarios
    case.json, mesh.npz             parameters of the test case and mesh used

A scenario already computed with the same parameters is skipped: an interrupted
run can simply be started again.
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np

from cases import CASES, RESULTS, make_hydrograph, make_solver
from figures import fig_snapshots


def folder(case):
    return os.path.join(RESULTS, case, "snapshots")


def scenario_file(case, k):
    return os.path.join(folder(case), "scenarios", f"scenario_{k:03d}.npz")


def latin_hypercube(n, ranges, seed):
    """n points; each range is cut into n equal intervals, each receiving exactly one point."""
    rng = np.random.default_rng(seed)
    points = np.empty((n, len(ranges)))
    for d, (a, b) in enumerate(ranges):
        u = (rng.permutation(n) + rng.random(n)) / n
        points[:, d] = a + (b - a) * u
    return points


def check_case(case):
    """Stop if the parameters of the test case were changed after the simulations."""
    with open(os.path.join(folder(case), "case.json")) as f:
        saved = json.load(f)
    current = json.loads(json.dumps(CASES[case]))           # same format as the file
    changed = [k for k in saved if saved[k] != current.get(k)]
    if changed:
        raise RuntimeError(f"The parameters {changed} of '{case}' differ from those of the "
                           f"simulations in {folder(case)}: run the step 'snapshots' again.")


# ------------------------------------------------------------------------------
def simulate_one(case, k, q_max, time_scale):
    """Simulate scenario k and save it (runs in a separate process)."""
    path = scenario_file(case, k)
    if os.path.exists(path):
        with np.load(path) as old:
            if np.isclose(old["q_max"], q_max) and np.isclose(old["time_scale"], time_scale):
                return None                                     # already computed
    p = CASES[case]
    r = make_solver(case).run(make_hydrograph(case, q_max, time_scale), p["t_end"], p["dt_output"])
    np.savez_compressed(path, h=r["h"], hu=r["hu"], hv=r["hv"], t=r["t"],
                        q_max=q_max, time_scale=time_scale, q_in=r["q_in"], q_out=r["q_out"],
                        front=r["front"], mass_error=r["mass_error"])
    return (f"  scenario {k:3d} | Q_max = {q_max:6.0f} m3/s | time scale = {time_scale / 60:5.1f} min | "
            f"{r['cpu_time']:4.0f} s | mass error {r['mass_error']:8.1e} | "
            f"final front {r['front'][-1] / 1000:5.2f} km")


def run(case, n=None, workers=None):
    """Simulate the n first scenarios of the Latin hypercube (all by default), then the figure."""
    p = CASES[case]
    parameters = latin_hypercube(p["n_scenarios"], [p["q_max_range"], p["time_scale_range"]], p["seed"])
    parameters = parameters[:n]
    os.makedirs(os.path.join(folder(case), "scenarios"), exist_ok=True)
    np.save(os.path.join(folder(case), "parameters.npy"), parameters)
    with open(os.path.join(folder(case), "case.json"), "w") as f:
        json.dump(p, f, indent=2)
    solver = make_solver(case)
    np.savez(os.path.join(folder(case), "mesh.npz"), x=solver.x, y=solver.y, z=solver.z,
             channel_mask=solver.channel_mask)

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(parameters)} scenarios on {workers} processes -> {folder(case)}")
    start, skipped = time.time(), 0
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(simulate_one, case, k, q, ts) for k, (q, ts) in enumerate(parameters)]
        for job in as_completed(jobs):
            message = job.result()
            if message is None:
                skipped += 1
            else:
                print(message)
    if skipped:
        print(f"  {skipped} scenarios already computed (skipped)")
    print(f"Done in {(time.time() - start) / 60:.1f} min")
    figure(case)


def figure(case):
    """Summary of all the simulations (reads only t, q_in, front: fast)."""
    parameters = np.load(os.path.join(folder(case), "parameters.npy"))
    keys = ("t", "q_in", "front", "mass_error", "q_out")
    data = []
    for k in range(len(parameters)):
        with np.load(scenario_file(case, k)) as f:
            data.append({key: f[key] for key in keys})
    errors = [abs(float(d["mass_error"])) for d in data]
    fronts = [d["front"][-1] / 1000 for d in data]
    print(f"{len(data)} scenarios | largest mass error {max(errors):.1e} | "
          f"final front from {min(fronts):.2f} to {max(fronts):.2f} km")
    if max(d["q_out"].max() for d in data) > 1.0:
        print("WARNING: water leaves the domain in some scenarios -> reduce t_end")
    fig_snapshots.plot(CASES[case], parameters, data, os.path.join(RESULTS, case, "figures"))
