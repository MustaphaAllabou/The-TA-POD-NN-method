"""
Step 'verify': verification of the high-fidelity solver (Appendix A of the paper).

    1. lake at rest on the compound channel (well-balancing across the 4 m bank,
       with and without dry floodplains): velocities must stay at round-off level;
    2. dam break on a dry bed (Ritter 1892): profile and front against the analytical
       solution, on three grids (order of convergence);
    3. planar surface in a paraboloid (Thacker 1981, SWASHES): moving shoreline in 2D
       with wetting and drying, against the analytical solution, on three grids;
    4. mesh convergence on the test case itself: front position of one scenario
       on the mesh of the paper (40 m x 20 m) and on two finer meshes.

Results in results/<case>/verify/verify.json and the figure fig_verification.png.
    python main.py ramp verify      (about 10 minutes, mostly the finest mesh of test 4)
"""
import json
import os
import time

import numpy as np

from cases import CASES, RESULTS, make_hydrograph
from figures import fig_verification
from tapodnn.solver import G, ShallowWaterSolver


class NoInflow:
    """Negligible discharge (1e-9 m3/s): the inflow boundary then acts as a wall.
    (Exactly zero would give 0/0 in the inflow flux of a dry boundary cell.)"""
    def discharge(self, t):
        return 1e-9 + 0.0 * np.asarray(t, float)


def flat_solver(length, width, nx, ny, manning=0.0):
    """Frictionless (by default), horizontal, rectangular channel: every row is 'main channel'."""
    return ShallowWaterSolver(length, width, nx, ny, channel=(-1.0, width + 1.0), bed_slope=0.0,
                              bank_height=0.0, manning_channel=manning, manning_floodplain=manning)


# ==============================================================================
def lake_at_rest(p, level, t_end=600.0):
    """Still water of free surface `level` (above the channel bed) on the compound channel."""
    s = ShallowWaterSolver(p["length"], p["width"], p["nx"], p["ny"], p["channel"], 0.0,
                           p["bank_height"], p["manning_channel"], p["manning_floodplain"])
    h0 = np.maximum(level - s.z, 0.0)
    r = s.run(NoInflow(), t_end, t_end, h0=h0)
    u = np.abs(r["hu"][-1]) / np.maximum(r["h"][-1], s.h_dry)
    return dict(level=level, max_velocity=float(u.max()),
                max_depth_change=float(np.abs(r["h"][-1] - h0).max()), mass_error=float(r["mass_error"]))


def ritter(dx, h0=1.0, length=2000.0, x0=600.0, t=150.0):
    """Dam break on a dry bed: water of depth h0 for x < x0, dry beyond, released at t = 0."""
    nx = int(round(length / dx))
    s = flat_solver(length, 3 * dx, nx, 3)
    depth0 = np.where(s.x < x0, h0, 0.0) * np.ones((3, 1))
    r = s.run(NoInflow(), t, t, h0=depth0)
    c0 = np.sqrt(G * h0)
    xi = (s.x - x0) / t
    exact = np.where(xi < -c0, h0, np.where(xi < 2 * c0, (2 * c0 - xi) ** 2 / (9 * G), 0.0))
    h = r["h"][-1, 1].astype(float)
    threshold = s.h_front                                    # 5 cm, as for the snapshots
    exact_front = x0 + t * (2 * c0 - 3 * np.sqrt(G * threshold))
    return dict(dx=dx, x=s.x, h=h, exact=exact,
                l1=float(np.abs(h - exact).sum() / np.abs(exact).sum()),
                front=float(r["front"][-1]), exact_front=float(exact_front),
                mass_error=float(r["mass_error"]))


def thacker(n, a=1.0, h0=0.1, eta=0.5, length=4.0, periods=1.0):
    """Planar surface in a paraboloid (Thacker 1981; SWASHES test 4.2.2), frictionless."""
    s = flat_solver(length, length, n, n)
    X, Y = np.meshgrid(s.x - length / 2, s.y - length / 2)
    s.z = -h0 * (1.0 - (X ** 2 + Y ** 2) / a ** 2)
    s.z_ghost = np.pad(s.z, 1, mode="edge")
    omega = np.sqrt(2 * G * h0) / a

    def exact(t):
        h = eta * h0 / a ** 2 * (2 * X * np.cos(omega * t) + 2 * Y * np.sin(omega * t) - eta) - s.z
        return np.maximum(h, 0.0)

    t_end = periods * 2 * np.pi / omega
    h_init = exact(0.0)
    wet = h_init > 0
    r = s.run(NoInflow(), t_end, t_end / 4, h0=h_init,
              hu0=np.where(wet, h_init * 0.0, 0.0), hv0=np.where(wet, h_init * eta * omega, 0.0))
    errors = [float(np.abs(r["h"][i] - exact(t)).sum() / np.abs(exact(t)).sum())
              for i, t in enumerate(r["t"])]
    row = n // 2                                             # cross-section y = L/2
    return dict(n=n, dx=length / n, x=s.x - length / 2, t=r["t"], l1=errors,
                h_section=r["h"][:, row].astype(float),
                exact_section=np.array([exact(t)[row] for t in r["t"]]),
                z_section=s.z[row], mass_error=float(r["mass_error"]))


def mesh_convergence(case, factors=(1, 2, 4)):
    """Front of the central scenario on the mesh of the paper and on meshes refined by `factors`."""
    p = CASES[case]
    q_max = 0.5 * sum(p["q_max_range"])
    time_scale = 0.5 * sum(p["time_scale_range"])
    out = []
    for f in factors:
        start = time.time()
        s = ShallowWaterSolver(p["length"], p["width"], f * p["nx"], f * p["ny"], p["channel"],
                               p["bed_slope"], p["bank_height"], p["manning_channel"],
                               p["manning_floodplain"])
        r = s.run(make_hydrograph(case, q_max, time_scale), p["t_end"], p["dt_output"])
        out.append(dict(dx=s.dx, dy=s.dy, t=r["t"], front=r["front"],
                        mass_error=float(r["mass_error"]), minutes=(time.time() - start) / 60))
        print(f"    mesh {s.dx:5.1f} m x {s.dy:4.1f} m: final front {r['front'][-1] / 1000:.3f} km "
              f"({out[-1]['minutes']:.1f} min)")
    return dict(q_max=q_max, time_scale=time_scale, runs=out)


# ==============================================================================
def run(case, quick=0):
    """quick=1: coarser grids, for a fast check of the code (not for the paper)."""
    p = CASES[case]
    folder = os.path.join(RESULTS, case, "verify")
    os.makedirs(folder, exist_ok=True)

    print("1. lake at rest on the compound channel")
    lakes = [lake_at_rest(p, level) for level in (2.0, 6.0)]
    for r in lakes:
        print(f"    level {r['level']:.0f} m: max |u| = {r['max_velocity']:.1e} m/s, "
              f"max |h - h0| = {r['max_depth_change']:.1e} m")

    print("2. dam break on a dry bed (Ritter)")
    ritters = [ritter(dx) for dx in ((20.0, 10.0, 5.0) if quick else (10.0, 5.0, 2.5))]
    for r in ritters:
        print(f"    dx = {r['dx']:4.1f} m: L1 error {100 * r['l1']:.2f} %, front {r['front']:.0f} m "
              f"(exact {r['exact_front']:.0f} m)")
    order_r = np.polyfit(np.log([r["dx"] for r in ritters]), np.log([r["l1"] for r in ritters]), 1)[0]
    print(f"    observed order of convergence: {order_r:.2f}")

    print("3. planar surface in a paraboloid (Thacker)")
    thackers = [thacker(n) for n in ((25, 50, 100) if quick else (50, 100, 200))]
    for r in thackers:
        print(f"    {r['n']} x {r['n']} cells: L1 error after one period {100 * r['l1'][-1]:.2f} %")
    order_t = np.polyfit(np.log([r["dx"] for r in thackers]),
                          np.log([r["l1"][-1] for r in thackers]), 1)[0]
    print(f"    observed order of convergence: {order_t:.2f}")

    print("4. mesh convergence on the test case (central scenario)")
    mesh = mesh_convergence(case, (1, 2) if quick else (1, 2, 4))
    finest = mesh["runs"][-1]
    for r in mesh["runs"][:-1]:
        gap = np.abs(r["front"] - finest["front"]).max()
        print(f"    mesh {r['dx']:.0f} m: largest front difference with the finest mesh {gap:.0f} m "
              f"({gap / r['dx']:.1f} cells)")

    summary = dict(lake_at_rest=lakes,
                   ritter=[{k: r[k] for k in ("dx", "l1", "front", "exact_front", "mass_error")}
                           for r in ritters], ritter_order=float(order_r),
                   thacker=[dict(n=r["n"], l1_one_period=r["l1"][-1], mass_error=r["mass_error"])
                            for r in thackers], thacker_order=float(order_t),
                   mesh=[dict(dx=r["dx"], dy=r["dy"], final_front=float(r["front"][-1]),
                              max_front_gap_to_finest=float(np.abs(r["front"] - finest["front"]).max()),
                              minutes=r["minutes"]) for r in mesh["runs"]])
    with open(os.path.join(folder, "verify.json"), "w") as f:
        json.dump(summary, f, indent=2)
    fig_verification.plot(ritters, thackers, mesh, os.path.join(RESULTS, case, "figures"))
