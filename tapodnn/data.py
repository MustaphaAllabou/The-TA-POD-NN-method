"""
The data of one split, as prepared by the step 'reduce'.

Files read in results/<case>/reduce/:
    snapshots_info.npz   one value per snapshot: t, q_max, time_scale, scenario, front, valid
    U_raw.npy            physical snapshots  (n_snapshots, 3 ny nx),   memory-mapped
    W_dilated.npy        registered snapshots (n_snapshots, 3 ny n_ref), memory-mapped
    split_<k>/pod_raw.npz, pod_dilated.npz, reduce.npz (coefficients a of all snapshots)

Snapshots with a front below s_min are not valid (excluded everywhere).
"""
import os

import numpy as np

from .pod import POD


class Dataset:
    """Snapshots, POD bases and coefficients of one split.

    labels     : set of each scenario: 'train', 'val', 'test' (or 'out', not used)
    pod_folder : None -> POD of the step 'reduce' (all training scenarios);
                 a folder -> POD recomputed on the training scenarios of `labels` (data-scarcity study)
    """

    def __init__(self, reduce_folder, split, labels, Nrb_max=100, pod_folder=None,
                 pod_method="eig"):
        info = np.load(os.path.join(reduce_folder, "snapshots_info.npz"))
        self.t, self.q_max, self.time_scale = info["t"], info["q_max"], info["time_scale"]
        self.scenario, self.front, self.valid = info["scenario"], info["front"], info["valid"]
        self.nt, self.ny, self.nx = int(info["nt"]), int(info["ny"]), int(info["nx"])
        self.n_ref = len(info["xi"])
        self.X = np.column_stack([self.t, self.time_scale, self.q_max])    # network inputs (t, mu)
        self.labels = labels
        self.label = np.repeat(labels, self.nt)                           # set of each snapshot
        self.U = np.load(os.path.join(reduce_folder, "U_raw.npy"), mmap_mode="r")
        self.W = np.load(os.path.join(reduce_folder, "W_dilated.npy"), mmap_mode="r")

        self.pod, self.a = {}, {}
        if pod_folder is None:
            folder = os.path.join(reduce_folder, f"split_{split}")
            stored = np.load(os.path.join(folder, "reduce.npz"))
            for name in ("raw", "dilated"):
                self.pod[name] = POD.load(os.path.join(folder, f"pod_{name}.npz"))
                self.a[name] = stored[f"a_{name}"].astype(np.float64)
        else:
            os.makedirs(pod_folder, exist_ok=True)
            for name, M in (("raw", self.U), ("dilated", self.W)):
                path = os.path.join(pod_folder, f"pod_{name}.npz")
                if os.path.exists(path):
                    self.pod[name] = POD.load(path)
                else:
                    self.pod[name] = POD(Nrb_max=Nrb_max, method=pod_method).fit(M, self.rows("train"))
                    self.pod[name].save(path)
                self.a[name] = coefficients_of_valid(self.pod[name], M, self.valid)

    def rows(self, name):
        """Indices of the valid snapshots of a set ('train', 'val' or 'test')."""
        return np.flatnonzero((self.label == name) & self.valid)

    def fields(self, rows):
        """High-fidelity fields (n, 3, ny, nx)."""
        return np.asarray(self.U[rows], np.float64).reshape(-1, 3, self.ny, self.nx)

    def registered(self, rows):
        """Exact registered fields (n, 3, ny, n_ref)."""
        return np.asarray(self.W[rows], np.float64).reshape(-1, 3, self.ny, self.n_ref)

    def test_scenarios(self):
        """(scenario, rows) of every test scenario, in increasing order."""
        test = self.rows("test")
        return [(k, test[self.scenario[test] == k]) for k in np.unique(self.scenario[test])]


def coefficients_of_valid(pod, M, valid, dtype=np.float64):
    """Coefficients of all the valid snapshots of M (NaN for the others), block by block."""
    rows = np.flatnonzero(valid)
    a = np.full((len(valid), pod.Brb.shape[1]), np.nan, dtype)
    for b in range(0, len(rows), 2000):
        a[rows[b:b + 2000]] = pod.coefficients(M[rows[b:b + 2000]])
    return a
