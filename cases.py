"""
All the parameters of the paper, in one place.

CASES : the two test cases (channel, mesh, hydrograph, sampling)
ROM   : the settings of the reduced-order models (the same for both cases)

Do not change CASES after the step 'snapshots': the simulations would no longer
match (the step 'reduce' checks it against results/<case>/snapshots/case.json).
"""
import os

from tapodnn.hydrographs import GaussianHydrograph, RampHydrograph
from tapodnn.registration import make_grid
from tapodnn.solver import ShallowWaterSolver

# folder of all the results (snapshots, POD, networks, tables, figures)
RESULTS = os.environ.get("TAPODNN_RESULTS", "results_eig")

CASES = {
    # ----- test case A: Q(t) = Q_max (1 - exp(-t / tau)) ---------------------------
    "ramp": dict(
        length=20000.0, width=300.0,           # channel [m]
        nx=500, ny=15,                         # cells: dx = 40 m, dy = 20 m
        channel=(120.0, 180.0),                # transverse limits of the main channel [m]
        bed_slope=1e-3,
        bank_height=4.0,                       # floodplains 4 m higher [m]
        manning_channel=0.03, manning_floodplain=0.06,
        q_max_range=(800.0, 2500.0),           # [m3/s]
        time_scale_range=(300.0, 1800.0),      # tau [s]
        time_scale_name="tau",
        t_end=1.5 * 3600.0,                    # [s]
        dt_output=60.0,                        # one snapshot every 60 s
        n_scenarios=400,
        seed=2026,                             # seed of the Latin hypercube
    ),
    # ----- test case B: Gaussian wave of peak Q_max at t_peak ----------------------
    "gaussian": dict(
        length=30000.0, width=300.0,
        nx=750, ny=15,
        channel=(120.0, 180.0),
        bed_slope=1e-3,
        bank_height=4.0,
        manning_channel=0.03, manning_floodplain=0.06,
        q_max_range=(800.0, 2500.0),
        time_scale_range=(1200.0, 3000.0),     # t_peak [s]
        time_scale_name="t_peak",
        t_end=2.0 * 3600.0,
        dt_output=90.0,
        n_scenarios=400,
        seed=2026,
    ),
}

# small case for tests and for the tutorial (1 to 2 minutes of simulation in all)
CASES["mini"] = dict(CASES["ramp"], length=6000.0, nx=150, t_end=1200.0, n_scenarios=20)

ROM = dict(
    train_fraction=0.70, val_fraction=0.15,    # 280 / 60 / 60 scenarios
    split_seeds=(0, 1, 2),                     # split 0 is the one shown in the figures
    network_seeds=(0, 1, 2),
    n_study=(10, 20, 40, 80),                  # data-scarcity study (split 0)
    s_min=400.0,                               # snapshots with a front below 400 m excluded [m]
    n_ref=500,                                 # points of the reference grid
    Nrb_max=100,                               # POD modes kept
    pod_method="eig",          # exact POD, C = S^T S or S S^T (the smaller)
    Nrb=40,                                    # main models
    Nrb_ea=20, Ner=20,                         # error-aware ablation (same total rank)
    network=dict(width=128, depth=4, epochs=2000, learning_rate=1e-3, batch_size=256),
    front_network=dict(width=64, depth=3, epochs=2000, learning_rate=1e-3, batch_size=256),
)


# ensemble forecast (Section 6.7): uncertain forecast around a central hydrograph
#   q_max uniform in centre * (1 -/+ q_spread), time scale uniform in centre -/+ ts_spread
#   (both inside the training ranges, so that no training is needed)
ENSEMBLE = dict(
    centre={"gaussian": (1800.0, 35 * 60.0), "ramp": (1800.0, 15 * 60.0)},   # default: middle
    q_spread=0.20, ts_spread=5 * 60.0,
    members=10000, hf_members=50, seed=7,
    x_observation=0.5,        # point where the arrival time of the water is forecast (x / L)
    batch=20,                 # members reconstructed together (memory)
)


def make_hydrograph(case, q_max, time_scale):
    """Hydrograph of one scenario."""
    if CASES[case]["time_scale_name"] == "tau":
        return RampHydrograph(q_max, tau=time_scale, q_min=1.0)
    return GaussianHydrograph(q_max, t_peak=time_scale, q_base=10.0)


def make_solver(case):
    """High-fidelity solver on the channel of a test case."""
    p = CASES[case]
    return ShallowWaterSolver(p["length"], p["width"], p["nx"], p["ny"], p["channel"],
                              p["bed_slope"], p["bank_height"],
                              p["manning_channel"], p["manning_floodplain"])


def grid_of(case):
    """Mesh and reference grid of a test case."""
    p = CASES[case]
    return make_grid(p["length"], p["width"], p["nx"], p["ny"], ROM["n_ref"])
