"""
Step 'ensemble': application to an ensemble flood forecast (Section 6.7).

An uncertain forecast of the inflow hydrograph (cases.ENSEMBLE) is sampled into
`members` hydrographs, all simulated with the TA-POD-NN with mass closure (model of split 0,
seed 0, all training scenarios). Products for the decision:
    - front position along time: median and 5-95 % band;
    - arrival time of the water at x_observation (first time the front passes this point),
      as a cumulative probability;
    - probability of each cell being flooded (h > 5 cm) at some time during the event.
`hf_members` of the hydrographs are also simulated with the HF solver (in parallel), and the
reduced model is compared with it on these same members (front, arrival time, flooded area).

The members are processed by batches and only the depth is rebuilt: the fields of 10 000
events would not fit in memory.
    python main.py gaussian ensemble       (a few minutes)
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from cases import CASES, ENSEMBLE, RESULTS, ROM, grid_of, make_hydrograph, make_solver
from figures import fig_ensemble
from tapodnn.closure import mass_closure
from tapodnn.registration import to_physical
from workflow.train import load_run

H_WET = 0.05            # a cell is flooded when h > 5 cm (same threshold as the front)


def members(case):
    """Parameters (q_max, time scale) of the ensemble: uniform around the central forecast."""
    p = CASES[case]
    q0, ts0 = ENSEMBLE["centre"].get(case, (np.mean(p["q_max_range"]), np.mean(p["time_scale_range"])))
    rng = np.random.default_rng(ENSEMBLE["seed"])
    n = ENSEMBLE["members"]
    q = rng.uniform(q0 * (1 - ENSEMBLE["q_spread"]), q0 * (1 + ENSEMBLE["q_spread"]), n)
    ts = rng.uniform(ts0 - ENSEMBLE["ts_spread"], ts0 + ENSEMBLE["ts_spread"], n)
    return np.column_stack([q, ts]), (q0, ts0)


def arrival_time(times, fronts, x_obs):
    """First time the front passes x_obs (linear interpolation between outputs), NaN if never."""
    out = np.full(len(fronts), np.nan)
    for m, s in enumerate(fronts):
        k = np.flatnonzero(s >= x_obs)
        if k.size:
            k = k[0]
            out[m] = times[k] if k == 0 else np.interp(x_obs, [s[k - 1], s[k]], [times[k - 1], times[k]])
    return out


# ------------------------------------------------------------------------------ reduced model
def rom_members(case, parameters, times):
    """Fronts (members, nt) and flooded-at-some-time masks (members, ny, nx) of the TA-POD-NN."""
    data, grid, _, nets = load_run(case, ROM["split_seeds"][0], None, ROM["network_seeds"][0])
    pod = data.pod["dilated"]
    n_h = data.ny * data.n_ref                                   # the depth block of a snapshot
    B_h, mean_h, scale_h = pod.Brb[:n_h, :ROM["Nrb"]], pod.mean[:n_h], pod.scale[:n_h]
    nt = len(times)
    fronts = np.zeros((len(parameters), nt))
    flooded = np.zeros((len(parameters), data.ny, data.nx), dtype=bool)
    for b in range(0, len(parameters), ENSEMBLE["batch"]):
        batch = parameters[b:b + ENSEMBLE["batch"]]
        X = np.column_stack([np.tile(times, len(batch)), np.repeat(batch[:, 1], nt),
                             np.repeat(batch[:, 0], nt)])            # (t, time scale, q_max)
        a = nets["ta"].predict(X)
        W_h = (mean_h + scale_h * (a @ B_h.T)).reshape(-1, data.ny, data.n_ref)
        V_in = np.concatenate([make_hydrograph(case, q, ts).volume(times) for q, ts in batch])
        s = mass_closure(W_h, V_in, grid)
        fronts[b:b + len(batch)] = s.reshape(len(batch), nt)
        for m in range(len(batch)):
            rows = slice(m * nt, (m + 1) * nt)
            h_max = np.max([to_physical(W_h[k], s[k], grid) for k in range(rows.start, rows.stop)],
                           axis=0)
            flooded[b + m] = h_max > H_WET
    return fronts, flooded


# ------------------------------------------------------------------------------ HF solver
def hf_member(case, q_max, time_scale):
    """One HF simulation: front along time and flooded-at-some-time mask (separate process)."""
    p = CASES[case]
    start = time.perf_counter()
    r = make_solver(case).run(make_hydrograph(case, q_max, time_scale), p["t_end"], p["dt_output"])
    return r["front"][1:], r["h"].max(axis=0) > H_WET, time.perf_counter() - start   # t > 0


def hf_members(case, parameters):
    workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        out = list(pool.map(hf_member, [case] * len(parameters), parameters[:, 0], parameters[:, 1]))
    return (np.array([o[0] for o in out]), np.array([o[1] for o in out]),
            np.array([o[2] for o in out]))


# ------------------------------------------------------------------------------
def run(case):
    p = CASES[case]
    folder = os.path.join(RESULTS, case, "ensemble")
    os.makedirs(folder, exist_ok=True)
    parameters, centre = members(case)
    # output times of the solver, without t = 0 (no water yet: the closure is not defined)
    times = np.arange(p["dt_output"], p["t_end"] + 1e-9, p["dt_output"])
    x_obs = ENSEMBLE["x_observation"] * p["length"]
    n_hf = ENSEMBLE["hf_members"]

    path = os.path.join(folder, "ensemble.npz")
    if os.path.exists(path):
        d = np.load(path)
        fronts, flooded_p, rom_seconds = d["fronts"], d["flooded_probability"], float(d["rom_seconds"])
        hf_fronts, hf_flooded, hf_seconds = d["hf_fronts"], d["hf_flooded"], d["hf_seconds"]
        rom_flooded_hf = d["rom_flooded_hf_members"]
        print(f"  ensemble read from {path}")
    else:
        print(f"  {len(parameters)} members with the TA-POD-NN ...")
        start = time.perf_counter()
        fronts, flooded = rom_members(case, parameters, times)
        rom_seconds = time.perf_counter() - start
        flooded_p = flooded.mean(axis=0)
        rom_flooded_hf = flooded[:n_hf]
        print(f"  {n_hf} members with the HF solver ...")
        hf_fronts, hf_flooded, hf_seconds = hf_members(case, parameters[:n_hf])
        np.savez(path, parameters=parameters, times=times, fronts=fronts,
                 flooded_probability=flooded_p, rom_seconds=rom_seconds, hf_fronts=hf_fronts,
                 hf_flooded=hf_flooded, hf_seconds=hf_seconds, rom_flooded_hf_members=rom_flooded_hf)

    # comparison on the members computed by both
    arrival = arrival_time(times, fronts, x_obs)
    hf_arrival = arrival_time(times, hf_fronts, x_obs)
    gap = np.abs(fronts[:n_hf] - hf_fronts)
    both = np.isfinite(arrival[:n_hf]) & np.isfinite(hf_arrival)
    union = (rom_flooded_hf | hf_flooded).sum(axis=(1, 2))
    iou = (rom_flooded_hf & hf_flooded).sum(axis=(1, 2)) / np.maximum(union, 1)
    print(f"  forecast centre: Q_max = {centre[0]:.0f} m3/s, time scale = {centre[1] / 60:.0f} min; "
          f"observation point x = {x_obs / 1000:.1f} km")
    print(f"  TA-POD-NN: {len(parameters)} members in {rom_seconds:.0f} s "
          f"({1e3 * rom_seconds / len(parameters):.1f} ms per event)")
    print(f"  HF solver: {np.mean(hf_seconds):.2f} s per event, i.e. "
          f"{np.mean(hf_seconds) * len(parameters) / 3600:.1f} h for the whole ensemble on one core")
    print(f"  on the {n_hf} common members: front error mean {gap.mean():.1f} m, max {gap.max():.0f} m; "
          f"arrival time error mean {np.mean(np.abs(arrival[:n_hf] - hf_arrival)[both]) / 60:.2f} min, "
          f"max {np.max(np.abs(arrival[:n_hf] - hf_arrival)[both]) / 60:.2f} min; "
          f"flooded area overlap (IoU) mean {iou.mean():.3f}, min {iou.min():.3f}")
    reached = np.isfinite(arrival).mean()
    print(f"  probability that the water reaches x = {x_obs / 1000:.0f} km during the event: "
          f"{100 * reached:.1f} % (HF members: {100 * np.isfinite(hf_arrival).mean():.0f} %)")
    q = np.nanpercentile(arrival, [5, 50, 95]) / 60
    print(f"  arrival time at x = {x_obs / 1000:.0f} km: median {q[1]:.1f} min, 5-95 % [{q[0]:.1f}, {q[2]:.1f}] min")

    # the 50 % contours are compared on the SAME members (the colours use the whole ensemble)
    fig_ensemble.plot(case, p, parameters, centre, times, fronts, hf_fronts, arrival, hf_arrival,
                      x_obs, flooded_p, rom_flooded_hf.mean(axis=0), hf_flooded.mean(axis=0),
                      grid_of(case), os.path.join(RESULTS, case, "figures"))
