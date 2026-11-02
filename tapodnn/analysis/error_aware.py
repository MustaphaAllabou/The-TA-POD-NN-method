"""
Error-aware correction by PROJECTION errors (EA-POD-NN of Allabou et al. 2024, Algorithm 1),
applied here in the reference frame of the TA-POD-NN.

On the training snapshots, in the normalised reference frame w~ = (w - mean) / scale:

    1. projection errors on the first N_rb dilated POD modes
           e = w~ - B_rb B_rb^T w~                                   (Allabou et al., eq. 16)
    2. POD of the error matrix E = [e_1 | ... | e_n] with the same operations as for the
       snapshots -> error basis B_er (N_er modes)                    (eqs. 17-18)
           normalise=True : centring and one scale per variable, as for the snapshots here
           normalise=False: plain POD, as in Allabou et al. 2024
    3. a second network (t, mu) -> b, with b = B_er^T (e - mean_e) / scale_e   (eqs. 19-20)
    4. prediction  w~ = B_rb a + mean_e + scale_e (B_er b),  w = mean + scale w~   (eq. 21)
       then the front from the mass closure.

Property: with normalise=False, E = (I - B_rb B_rb^T) S, so B_er spans exactly the dilated
POD modes N_rb+1 ... N_rb+N_er, and b are their coefficients. With normalise=True the
scales of the errors weight h, hu, hv differently, and B_er is a different subspace.
error_basis_overlap() measures it.
"""
import os

import numpy as np

from ..closure import mass_closure
from ..network import Regressor
from ..pod import POD
from ..rom import physical_fields


def projection_errors(data, rows, Nrb):
    """Normalised projection errors (n, N_w) of the snapshots `rows` on the Nrb first modes."""
    pod = data.pod["dilated"]
    W = (np.asarray(data.W[rows], np.float64) - pod.mean) / pod.scale
    B = pod.Brb[:, :Nrb]
    return W - (W @ B) @ B.T


def error_basis(data, Nrb, Ner, normalise=True, method="eig"):
    """2. POD of the projection errors of the training snapshots -> POD object (its Brb is B_er),
    exact, as for the snapshots."""
    read = lambda block: projection_errors(data, block, Nrb)
    return POD(Nrb_max=Ner, method=method).fit(
        read, data.rows("train"), normalise=normalise)


def error_basis_overlap(data, pod_e, Nrb):
    """How much of span(B_er) lies in span(dilated POD modes Nrb+1 ... Nrb+Ner):
    mean of the squared cosines of the principal angles (1 = same subspace, 0 = orthogonal)."""
    Ner = pod_e.Brb.shape[1]
    Q = data.pod["dilated"].Brb[:, Nrb:Nrb + Ner]
    return float(np.mean(np.linalg.svd(Q.T @ pod_e.Brb, compute_uv=False) ** 2))


def fit_error_aware(data, Nrb, Ner, settings, normalise=True, method="eig"):
    """Error basis and the network of its coefficients b (steps 2 and 3)."""
    pod_e = error_basis(data, Nrb, Ner, normalise, method)
    train, val = data.rows("train"), data.rows("val")
    b = np.full((len(data.t), Ner), np.nan)
    for rows in (train, val):
        for i in range(0, len(rows), 2000):
            block = rows[i:i + 2000]
            b[block] = pod_e.coefficients(projection_errors(data, block, Nrb))
    b_net = Regressor().fit(data.X[train], b[train], data.X[val], b[val], settings,
                            name=f"EA b (Ner={Ner})")
    return pod_e, b_net


def ea_reference_fields(data, a, pod_e, b):
    """4. Corrected fields in the reference frame (n, 3, ny, n_ref)."""
    pod = data.pod["dilated"]
    Z = a @ pod.Brb[:, :a.shape[1]].T + pod_e.reconstruct(b)
    return (pod.mean + pod.scale * Z).reshape(-1, 3, data.ny, data.n_ref)


def ea_predict(data, net, pod_e, b_net, rows, grid, V_in):
    """Corrected physical fields (n, 3, ny, nx) and fronts (mass closure)."""
    W = ea_reference_fields(data, net.predict(data.X[rows]), pod_e, b_net.predict(data.X[rows]))
    fronts = mass_closure(W[:, 0], V_in, grid)
    return physical_fields(W, fronts, grid), fronts


def save_error_aware(folder, pod_e, b_net, tag):
    pod_e.save(os.path.join(folder, f"ea_{tag}_pod.npz"))
    b_net.save(os.path.join(folder, f"ea_{tag}_b.pt"))


def load_error_aware(folder, tag):
    path = os.path.join(folder, f"ea_{tag}_b.pt")
    if not os.path.exists(path):
        return None
    return POD.load(os.path.join(folder, f"ea_{tag}_pod.npz")), Regressor.load(path)
