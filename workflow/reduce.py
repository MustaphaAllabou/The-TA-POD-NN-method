"""
Step 'reduce': registration of the snapshots and POD (Sections 3.1-3.3 and 4.6).

    1. snapshot matrices (once, independent of the split):
           U_raw.npy      physical snapshots,  one row (h, hu, hv) per snapshot
           W_dilated.npy  registered snapshots on the reference grid xi = x / s_f
       snapshots with a front below s_min = 400 m are excluded (valid = False);
    2. for each split seed (results/<case>/reduce/split_<k>/):
           scenario-wise split 280 / 60 / 60, raw POD and dilated POD of the training
           snapshots, coefficients of all the snapshots, projection errors on the test set.

Files already computed are READ, not recomputed: on the results of the paper this
step only prints the summary and draws the figures.
"""
import os
import time

import numpy as np

from cases import CASES, RESULTS, ROM, grid_of
from figures import fig_pod, fig_split
from tapodnn.data import coefficients_of_valid
from tapodnn.pod import POD
from tapodnn.registration import to_physical, to_reference
from workflow.snapshots import check_case, scenario_file
from workflow.snapshots import folder as snapshots_folder

ENERGIES = (0.99, 0.999, 0.9999)
NRB_LIST = (5, 10, 20, 40, 80)          # dimensions of the projection test


def folder(case):
    return os.path.join(RESULTS, case, "reduce")


def split_scenarios(n, seed, n_subset=None):
    """Label of each scenario: 'train', 'val' or 'test' (all snapshots of a scenario together).

    n_subset: keep only n_subset training scenarios, the others become 'out' (data-scarcity study)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_train = int(round(ROM["train_fraction"] * n))
    n_val = int(round(ROM["val_fraction"] * n))
    labels = np.empty(n, dtype="<U5")
    labels[order[:n_train]] = "train"
    labels[order[n_train:n_train + n_val]] = "val"
    labels[order[n_train + n_val:]] = "test"
    if n_subset is not None and n_subset < n_train:
        labels[rng.permutation(order[:n_train])[n_subset:]] = "out"
    return labels


# ==============================================================================
def build_matrices(case):
    """1. The snapshot matrices U_raw.npy and W_dilated.npy, and snapshots_info.npz."""
    out, grid = folder(case), grid_of(case)
    check_case(case)
    parameters = np.load(os.path.join(snapshots_folder(case), "parameters.npy"))
    with np.load(scenario_file(case, 0)) as first:
        nt, ny, nx = first["h"].shape
        t = first["t"]
    n_snap = len(parameters) * nt
    U = np.lib.format.open_memmap(os.path.join(out, "U_raw.npy"), mode="w+",
                                  dtype=np.float32, shape=(n_snap, 3 * ny * nx))
    W = np.lib.format.open_memmap(os.path.join(out, "W_dilated.npy"), mode="w+",
                                  dtype=np.float32, shape=(n_snap, 3 * ny * grid.n_ref))
    front = np.zeros(n_snap)
    for k in range(len(parameters)):
        with np.load(scenario_file(case, k)) as d:
            fields = np.stack([d["h"], d["hu"], d["hv"]], axis=1).astype(np.float64)  # (nt, 3, ny, nx)
            s = d["front"]
        rows = slice(k * nt, (k + 1) * nt)
        U[rows] = fields.reshape(nt, -1)
        front[rows] = s
        registered = np.zeros((nt, 3, ny, grid.n_ref))
        for i in range(nt):
            if s[i] >= ROM["s_min"]:
                registered[i] = to_reference(fields[i], s[i], grid)
        W[rows] = registered.reshape(nt, -1)
    U.flush()
    W.flush()
    valid = front >= ROM["s_min"]
    print(f"Snapshot matrices: {n_snap} snapshots ({len(parameters)} scenarios x {nt} times), "
          f"{(~valid).sum()} excluded (front < {ROM['s_min']:.0f} m)")
    np.savez(os.path.join(out, "snapshots_info.npz"),
             t=np.tile(t, len(parameters)), q_max=np.repeat(parameters[:, 0], nt),
             time_scale=np.repeat(parameters[:, 1], nt),
             scenario=np.repeat(np.arange(len(parameters)), nt), front=front, valid=valid,
             parameters=parameters, x=grid.x, xi=grid.xi, nt=nt, ny=ny, nx=nx)


def reduce_split(case, seed):
    """2. Split, POD and projection errors of one split seed -> split_<seed>/."""
    p, grid = CASES[case], grid_of(case)
    out = os.path.join(folder(case), f"split_{seed}")
    os.makedirs(out, exist_ok=True)
    info = np.load(os.path.join(folder(case), "snapshots_info.npz"))
    parameters, front, valid, scenario = info["parameters"], info["front"], info["valid"], info["scenario"]
    nt, ny, nx = int(info["nt"]), int(info["ny"]), int(info["nx"])
    U = np.load(os.path.join(folder(case), "U_raw.npy"), mmap_mode="r")
    W = np.load(os.path.join(folder(case), "W_dilated.npy"), mmap_mode="r")

    # split, and the test scenario shown in the paper (closest to the centre of the range)
    labels = split_scenarios(len(parameters), seed)
    label = np.repeat(labels, nt)
    test = np.flatnonzero(labels == "test")
    low = np.array([p["q_max_range"][0], p["time_scale_range"][0]])
    high = np.array([p["q_max_range"][1], p["time_scale_range"][1]])
    demo = int(test[np.argmin((((parameters[test] - low) / (high - low) - 0.5) ** 2).sum(axis=1))])

    # POD of the training snapshots, and coefficients of all the valid snapshots
    train_rows = np.flatnonzero((label == "train") & valid)
    pods, a = {}, {}
    for name, M in (("raw", U), ("dilated", W)):
        start = time.time()
        pods[name] = POD(Nrb_max=ROM["Nrb_max"], method=ROM["pod_method"]).fit(M, train_rows)
        pods[name].save(os.path.join(out, f"pod_{name}.npz"))
        print(f"  POD {name:8s}: {len(train_rows)} snapshots x {M.shape[1]} values, "
              f"method {ROM['pod_method']} (C = {pods[name].correlation}), "
              f"{(time.time() - start) / 60:.1f} min")
    for name, M in (("raw", U), ("dilated", W)):
        a[name] = coefficients_of_valid(pods[name], M, valid, np.float32)[:, :ROM["Nrb_max"]]

    # projection errors on the test scenarios, in the physical space
    Nrb_list = [n for n in NRB_LIST if n <= ROM["Nrb_max"]]
    error = {name: np.zeros((len(Nrb_list), 3)) for name in pods}
    floor, norm = np.zeros(3), np.zeros(3)
    for k in test:
        rows = np.flatnonzero((scenario == k) & valid)
        true = np.asarray(U[rows], np.float64).reshape(-1, 3, ny, nx)
        norm += (true ** 2).sum(axis=(0, 2, 3))
        exact = np.asarray(W[rows], np.float64).reshape(-1, 3, ny, grid.n_ref)
        back = np.stack([to_physical(exact[i], front[j], grid) for i, j in enumerate(rows)])
        floor += ((back - true) ** 2).sum(axis=(0, 2, 3))          # registration alone
        for i_n, Nrb in enumerate(Nrb_list):
            raw = pods["raw"].reconstruct(a["raw"][rows, :Nrb]).reshape(true.shape)
            error["raw"][i_n] += ((raw - true) ** 2).sum(axis=(0, 2, 3))
            ref = pods["dilated"].reconstruct(a["dilated"][rows, :Nrb]).reshape(exact.shape)
            dil = np.stack([to_physical(ref[i], front[j], grid) for i, j in enumerate(rows)])
            error["dilated"][i_n] += ((dil - true) ** 2).sum(axis=(0, 2, 3))
    error = {name: np.sqrt(e / norm) for name, e in error.items()}
    floor = np.sqrt(floor / norm)
    np.savez(os.path.join(out, "reduce.npz"), seed=seed, labels=labels, label=label, demo=demo,
             a_raw=a["raw"], a_dilated=a["dilated"], Nrb_list=Nrb_list,
             error_raw=error["raw"], error_dilated=error["dilated"], floor=floor)


# ==============================================================================
def load_split(case, seed):
    """What the summary and the figures need, read from split_<seed>/."""
    out = os.path.join(folder(case), f"split_{seed}")
    r = np.load(os.path.join(out, "reduce.npz"))
    pods = {name: POD.load(os.path.join(out, f"pod_{name}.npz")) for name in ("raw", "dilated")}
    return dict(labels=r["labels"], demo=int(r["demo"]), Nrb_list=r["Nrb_list"], floor=r["floor"],
                error={"raw": r["error_raw"], "dilated": r["error_dilated"]},
                energies={name: pods[name].energies / pods[name].total_energy for name in pods},
                n_modes={name: [pods[name].n_modes(e) for e in ENERGIES] for name in pods})


def summary(case, splits):
    """Mean and standard deviation over the splits."""
    seeds = list(splits)
    print(f"\n===== {case}: summary over the {len(seeds)} splits (mean +/- standard deviation) =====")
    for name in ("raw", "dilated"):
        for i_e, e in enumerate(ENERGIES):
            values = [splits[s]["n_modes"][name][i_e] for s in seeds]
            text = (f"{np.mean(values):5.1f} +/- {np.std(values):4.1f}" if None not in values
                    else f"  > {ROM['Nrb_max']}")
            print(f"  POD {name:8s}: modes for {100 * e:6.2f} % of the energy = {text}")
    Nrb_list = splits[seeds[0]]["Nrb_list"]
    print("   Nrb | raw POD, error on h   | dilated POD, error on h")
    for i_n, Nrb in enumerate(Nrb_list):
        raw = [100 * splits[s]["error"]["raw"][i_n, 0] for s in seeds]
        dil = [100 * splits[s]["error"]["dilated"][i_n, 0] for s in seeds]
        print(f"   {Nrb:3d} | {np.mean(raw):6.2f} +/- {np.std(raw):4.2f} %    "
              f"| {np.mean(dil):6.3f} +/- {np.std(dil):5.3f} %")
    floors = [100 * splits[s]["floor"][0] for s in seeds]
    print(f"  floor of the registration on h: {np.mean(floors):.4f} +/- {np.std(floors):.4f} %")
    # decay rate: error ~ Nrb^(-alpha), least squares in log-log over Nrb = 5 ... 40
    # (the range of the reduced models; beyond, the dilated POD reaches the floor above)
    for name in ("raw", "dilated"):
        keep = Nrb_list <= 40
        e = np.mean([splits[s]["error"][name][:, 0] for s in seeds], axis=0)
        alpha = -np.polyfit(np.log(Nrb_list[keep]), np.log(e[keep]), 1)[0]
        print(f"  decay of the projection error ({name:7s} POD): ~ Nrb^-{alpha:.2f} "
              f"(Nrb = {', '.join(str(n) for n in Nrb_list[keep])})")


def run(case):
    out = folder(case)
    os.makedirs(out, exist_ok=True)
    matrices = [os.path.join(out, f) for f in ("snapshots_info.npz", "U_raw.npy", "W_dilated.npy")]
    if all(os.path.exists(f) for f in matrices):
        print(f"Snapshot matrices found in {out} (read, not recomputed)")
    else:
        build_matrices(case)
    splits = {}
    for seed in ROM["split_seeds"]:
        if not os.path.exists(os.path.join(out, f"split_{seed}", "reduce.npz")):
            print(f"split {seed}: computing the POD ...")
            reduce_split(case, seed)
        splits[seed] = load_split(case, seed)
    summary(case, splits)

    p = CASES[case]
    parameters = np.load(os.path.join(out, "snapshots_info.npz"))["parameters"]
    figures = os.path.join(RESULTS, case, "figures")
    fig_split.plot(p, parameters, splits[ROM["split_seeds"][0]], figures)
    fig_pod.plot(splits, figures)
