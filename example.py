"""
TA-POD-NN in one file: the whole method of the paper on a small channel (less than a minute).

    python example.py

    1. simulate 20 flood scenarios with the shallow-water solver
    2. register the snapshots on the wetted region:      xi = x / s_f
    3. POD of the raw snapshots and of the registered snapshots
    4. networks (t, Q_max, tau) -> POD coefficients
    5. predict the test scenarios: POD-NN, and TA-POD-NN with the front from mass conservation
    6. errors, and a figure of the depth profiles

Same physics as test case A of the paper (compound channel, rising hydrograph), on a 6 km
channel and with few scenarios, so the numbers are not those of the paper. Only the core
of the method (folder tapodnn/) is used; workflow/ reproduces the paper itself.
"""
import matplotlib.pyplot as plt
import numpy as np

from tapodnn.closure import mass_closure
from tapodnn.hydrographs import RampHydrograph
from tapodnn.network import Regressor
from tapodnn.pod import POD
from tapodnn.registration import make_grid, to_physical, to_reference
from tapodnn.solver import ShallowWaterSolver

# ---------------------------------------------------------------- 1. high-fidelity snapshots
L, B, NX, NY = 6000.0, 300.0, 150, 15                 # channel 6 km x 300 m, cells 40 m x 20 m
solver = ShallowWaterSolver(L, B, NX, NY, channel=(120.0, 180.0), bed_slope=1e-3, bank_height=4.0,
                            manning_channel=0.03, manning_floodplain=0.06)
grid = make_grid(L, B, NX, NY, n_ref=500)              # physical grid and reference grid xi
rng = np.random.default_rng(0)
scenarios = np.column_stack([rng.uniform(800, 2500, 20), rng.uniform(300, 1800, 20)])  # Q_max, tau

U, X, front, V_in, scenario = [], [], [], [], []
for k, (q_max, tau) in enumerate(scenarios):
    hydrograph = RampHydrograph(q_max, tau)
    r = solver.run(hydrograph, t_end=1200.0, dt_output=60.0)          # 20 min, one snapshot a minute
    for i, t in enumerate(r["t"]):
        if r["front"][i] >= 400.0:                                   # skip the very first minutes
            U.append(np.stack([r["h"][i], r["hu"][i], r["hv"][i]]))  # (3, ny, nx)
            X.append([t, tau, q_max])                                # network inputs (t, mu)
            front.append(r["front"][i])
            V_in.append(hydrograph.volume(t))                        # inflow volume V_in(t; mu)
            scenario.append(k)
U, X, front, V_in, scenario = map(np.array, (U, X, front, V_in, scenario))
train, val, test = (np.flatnonzero(np.isin(scenario, s)) for s in (range(14), range(14, 17), range(17, 20)))
print(f"1. {len(U)} snapshots: {len(train)} training, {len(val)} validation, {len(test)} test")

# ---------------------------------------------------------------- 2. registration xi = x / s_f
W = np.stack([to_reference(U[j], front[j], grid) for j in range(len(U))])   # (n, 3, ny, n_ref)
print(f"2. registered snapshots: {U.shape[-1]} cells along x -> {W.shape[-1]} points along xi")

# ---------------------------------------------------------------- 3. POD (exact, correlation matrix)
pod_raw = POD(Nrb_max=40, method="eig").fit(U.reshape(len(U), -1), train)
pod_dil = POD(Nrb_max=40, method="eig").fit(W.reshape(len(W), -1), train)
for name, pod in (("raw", pod_raw), ("dilated", pod_dil)):
    print(f"3. {name:7s} POD: {pod.n_modes(0.999)} modes for 99.9 % of the energy")
N_RB = 20
a_raw = pod_raw.coefficients(U.reshape(len(U), -1), N_RB)                    # exact coefficients
a_dil = pod_dil.coefficients(W.reshape(len(W), -1), N_RB)

# ---------------------------------------------------------------- 4. networks (t, mu) -> coefficients
settings = dict(width=64, depth=3, epochs=1000, learning_rate=1e-3, batch_size=64, seed=0)
net_raw = Regressor().fit(X[train], a_raw[train], X[val], a_raw[val], settings, name="POD-NN")
net_dil = Regressor().fit(X[train], a_dil[train], X[val], a_dil[val], settings, name="TA-POD-NN")

# ---------------------------------------------------------------- 5. prediction of the test scenarios
U_true = U[test]
U_podnn = pod_raw.reconstruct(net_raw.predict(X[test])).reshape(U_true.shape)
W_pred = pod_dil.reconstruct(net_dil.predict(X[test])).reshape(-1, *W.shape[1:])
s_pred = mass_closure(W_pred[:, 0], V_in[test], grid)        # front from mass conservation
U_ta = np.stack([to_physical(W_pred[j], s_pred[j], grid) for j in range(len(test))])

# ---------------------------------------------------------------- 6. errors and figure
def error_h(U_pred):
    """Relative L2 error on the water depth over all the test snapshots."""
    return np.linalg.norm(U_pred[:, 0] - U_true[:, 0]) / np.linalg.norm(U_true[:, 0])

print(f"6. error on h: POD-NN {100 * error_h(U_podnn):.2f} %, TA-POD-NN {100 * error_h(U_ta):.2f} %")
print(f"   front error of the TA-POD-NN: {np.abs(s_pred - front[test]).mean():.0f} m on average")
volume = lambda h: h.sum(axis=(-2, -1)) * grid.dx * grid.dy
print(f"   volume error of the TA-POD-NN: {100 * np.mean(np.abs(volume(U_ta[:, 0]) / V_in[test] - 1)):.3f} %"
      f" (mass closure), POD-NN: {100 * np.mean(np.abs(volume(U_podnn[:, 0]) / V_in[test] - 1)):.2f} %")

j = len(test) - 1                                            # last snapshot of the last test scenario
row = NY // 2                                                # centre line of the main channel
plt.figure(figsize=(7, 3))
plt.plot(grid.x / 1000, U_true[j, 0, row], "k", lw=2, label="high fidelity")
plt.plot(grid.x / 1000, U_podnn[j, 0, row], label="POD-NN")
plt.plot(grid.x / 1000, U_ta[j, 0, row], "--", label="TA-POD-NN")
plt.axhline(0, color="k", lw=0.5)
plt.xlabel("x (km)")
plt.ylabel("h, main channel (m)")
plt.title(f"test scenario, t = {X[test][j, 0] / 60:.0f} min")
plt.legend()
plt.tight_layout()
plt.savefig("example.png", dpi=150)
print("   figure: example.png")
