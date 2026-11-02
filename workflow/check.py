"""
Step 'check': simulate the four corners of the parameter range.

All the scenarios lie inside the rectangle q_max_range x time_scale_range: if the four
corners behave correctly, so do all the scenarios. For each corner we check that
    * mass is conserved (relative error at round-off level);
    * no water leaves the domain (needed by the mass closure);
    * the front goes beyond s_min = 400 m (needed by the registration).
The flow regime is reported: 'overbank' if the floodplains get wet.
"""
import os

import numpy as np

from cases import CASES, RESULTS, ROM, make_hydrograph, make_solver
from figures import fig_check

FLOODPLAIN_ROW = 3          # a row in the middle of a floodplain


def run(case):
    p = CASES[case]
    solver = make_solver(case)
    corners = [(q, ts) for ts in p["time_scale_range"] for q in p["q_max_range"]]
    runs = []
    print(f"{'Q_max':>7} {p['time_scale_name']:>7} | {'front':>8} {'floodplain':>10} {'max depth':>9} "
          f"{'outflow':>9} {'mass error':>10} | regime   | checks")
    for q_max, ts in corners:
        r = solver.run(make_hydrograph(case, q_max, ts), p["t_end"], p["dt_output"])
        runs.append(r)
        front = r["front"][-1]
        wet = np.flatnonzero(r["h"][:, FLOODPLAIN_ROW].max(axis=0) > solver.h_front)
        floodplain_front = solver.x[wet[-1]] if wet.size else 0.0
        outflow = r["q_out"].max()
        checks = {"mass": abs(r["mass_error"]) < 1e-10,
                  "inside": outflow < 1.0 and front < p["length"] - 2 * solver.dx,
                  f"front > {ROM['s_min']:.0f} m": front > ROM["s_min"]}
        status = "OK" if all(checks.values()) else "PROBLEM: " + ", ".join(
            name for name, ok in checks.items() if not ok)
        print(f"{q_max:7.0f} {ts / 60:5.1f}mn | {front / 1000:6.2f}km {floodplain_front / 1000:8.2f}km "
              f"{r['h'][:, solver.front_row].max():7.2f} m {outflow:5.2f}m3/s {r['mass_error']:10.1e} | "
              f"{'overbank' if floodplain_front > 0 else 'in-bank':8s} | {status}")
    fig_check.plot(solver, p, corners, runs, FLOODPLAIN_ROW, os.path.join(RESULTS, case, "figures"))
