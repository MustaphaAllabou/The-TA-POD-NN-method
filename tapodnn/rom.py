"""
The reduced-order models (Section 3 of the paper).

POD-NN     u_h ~ mean + scale * (B_rb a(t, mu))                   (raw POD)
TA-POD-NN  w_h ~ mean + scale * (B_rb a(t, mu))  in the reference frame xi = x / s_f,
           then  u_h(x) = w_h(x / s_f),  with the front s_f given
               - by a second network                  (variant "NN front"), or
               - by the mass closure s_f = V_in / A   (variant "mass closure").

A model is just: a POD (pod.py) + a Regressor (network.py) predicting its coefficients.
"""
import numpy as np

from .closure import mass_closure
from .network import Regressor
from .registration import to_physical


def train_coefficients(data, pod_name, Nrb, settings, name):
    """Regressor (t, mu) -> the Nrb first POD coefficients of `pod_name` ('raw' or 'dilated')."""
    train, val = data.rows("train"), data.rows("val")
    a = data.a[pod_name][:, :Nrb]
    return Regressor().fit(data.X[train], a[train], data.X[val], a[val], settings, name=name)


def train_front(data, settings):
    """Regressor (t, mu) -> front position s_f."""
    train, val = data.rows("train"), data.rows("val")
    s = data.front[:, None]
    return Regressor().fit(data.X[train], s[train], data.X[val], s[val], settings,
                           centre=True, name="front")


# ------------------------------------------------------------------------------
def podnn_predict(data, net, rows):
    """POD-NN prediction (n, 3, ny, nx)."""
    a = net.predict(data.X[rows])
    return data.pod["raw"].reconstruct(a).reshape(-1, 3, data.ny, data.nx)


def reference_fields(data, a, Ber=None, b=None):
    """Field in the reference frame (n, 3, ny, n_ref) from coefficients a
    (and, optionally, an error correction B_er b)."""
    pod = data.pod["dilated"]
    Z = a @ pod.Brb[:, :a.shape[1]].T
    if Ber is not None:
        Z = Z + b @ Ber.T
    return (pod.mean + pod.scale * Z).reshape(-1, 3, data.ny, data.n_ref)


def physical_fields(W, fronts, grid):
    """Reference fields (n, 3, ny, n_ref) and fronts (n,) -> physical fields (n, 3, ny, nx)."""
    return np.stack([to_physical(W[k], fronts[k], grid) for k in range(len(W))])


def ta_predict(data, net, rows, grid, V_in=None, front_net=None):
    """TA-POD-NN prediction. Front from the mass closure if V_in is given, else from front_net.

    Returns the physical fields (n, 3, ny, nx), the fronts (n,) and the reference fields."""
    W = reference_fields(data, net.predict(data.X[rows]))
    if V_in is not None:
        fronts = mass_closure(W[:, 0], V_in, grid)
    else:
        fronts = front_net.predict(data.X[rows])[:, 0]
    return physical_fields(W, fronts, grid), fronts, W
