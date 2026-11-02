"""
Diagnostics of the mass closure on the test snapshots of one trained TA-POD-NN.

    1. volume residual eps_V after q = 0 ... 5 corrections, front error after 0, 3, 5;
    2. safeguards: A <= 0, V_in > L A, iteration stopped on a non-positive volume;
    3. closure applied to the EXACT registered profile (error of the closure alone);
    4. analytical V_in versus the volume stored in the high-fidelity solution;
    5. truncation of the negative predicted depths;
    6. the worst snapshots.
"""
import numpy as np

from ..closure import mass_closure
from ..rom import physical_fields, reference_fields


def closure_diagnostics(data, net, grid, inflow_volume, iterations=5, n_worst=5):
    """All the diagnostics on the valid test snapshots, as a dictionary of numbers."""
    dx, dy = grid.dx, grid.dy
    rows = data.rows("test")
    V_in = inflow_volume(rows)
    front = data.front[rows]
    h_true = data.fields(rows)[:, 0]
    V_hf = h_true.sum(axis=(1, 2)) * dx * dy

    W_pred = reference_fields(data, net.predict(data.X[rows]))[:, 0]
    W_exact = data.registered(rows)[:, 0]
    out = {"snapshots": int(len(rows))}

    # 1. residual and front error along the corrections
    it = mass_closure(W_pred, V_in, grid, iterations, details=True)
    for q in range(iterations + 1):
        r = it["residual"][:, q]
        out[f"eps_V_median_q{q}"] = float(np.median(r))
        out[f"eps_V_p95_q{q}"] = float(np.percentile(r, 95))
        out[f"eps_V_max_q{q}"] = float(r.max())
    for q in (0, 3, iterations):
        e = np.abs(it["s"][:, q] - front)
        out[f"front_mean_q{q}"], out[f"front_max_q{q}"] = float(e.mean()), float(e.max())

    # 2. safeguards
    error3 = np.abs(it["s"][:, 3] - front)
    out["area_nonpositive"] = int(it["area_nonpos"].sum())
    out["upper_bound"] = int(it["upper_bound"].sum())
    out["stopped"] = int(it["stopped"].sum())
    big = error3 > 1000.0
    out["front_error_above_1km"] = int(big.sum())
    out["above_1km_with_safeguard"] = int((big & (it["area_nonpos"] | it["upper_bound"]
                                                  | it["stopped"])).sum())

    # 3. closure on the exact profile
    exact = mass_closure(W_exact, V_in, grid, 3, details=True)
    for q, name in ((0, "continuous"), (3, "corrected")):
        e = exact["s"][:, q] - front
        out[f"exact_profile_{name}_bias"] = float(e.mean())
        out[f"exact_profile_{name}_mean"] = float(np.abs(e).mean())
        out[f"exact_profile_{name}_max"] = float(np.abs(e).max())

    # 4. analytical inflow volume versus HF volume
    gap = (V_in - V_hf) / V_hf
    out["Vin_vs_HF_mean"], out["Vin_vs_HF_max"] = float(gap.mean()), float(np.abs(gap).max())

    # 5. truncation of the negative depths
    s3 = it["s"][:, 3]
    W_pos = np.maximum(W_pred, 0.0)
    variants = {"signed (used)": (W_pred, s3),
                "truncated, same front": (W_pos, s3),
                "truncated, front recomputed": (W_pos, mass_closure(W_pos, V_in, grid))}
    norm = np.sqrt((h_true ** 2).sum())
    for name, (W, s) in variants.items():
        h = physical_fields(W[:, None], s, grid)[:, 0]
        V = h.sum(axis=(1, 2)) * dx * dy
        out[f"truncation[{name}]"] = dict(
            h=float(np.sqrt(((h - h_true) ** 2).sum()) / norm),
            mass=float(np.mean(np.abs(V - V_hf) / V_hf)),
            front_mean=float(np.abs(s - front).mean()),
            negative=float((h < -0.01).mean()))

    # 6. the worst snapshots
    area = dy * W_pred.mean(axis=-1).sum(axis=-1)
    out["worst"] = [dict(scenario=int(data.scenario[rows[k]]), t_min=float(data.t[rows[k]] / 60),
                         front_true=float(front[k]), front_closure=float(s3[k]),
                         front_exact_profile=float(exact["s"][k, 3]),
                         A=float(area[k]), V_in=float(V_in[k]),
                         area_nonpos=bool(it["area_nonpos"][k]),
                         upper_bound=bool(it["upper_bound"][k]), stopped=bool(it["stopped"][k]))
                    for k in np.argsort(error3)[::-1][:n_worst]]
    return out
