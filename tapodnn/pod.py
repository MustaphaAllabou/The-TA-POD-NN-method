"""
Proper orthogonal decomposition (Section 3.1 of the paper).

Snapshots are the ROWS of a matrix M (n snapshots x N_w values). Each row holds
the three variables (h, hu, hv) one after the other.

    1. centring and scaling  M~ = (M - mean) / scale
       (scale = one standard deviation per variable, so that h, hu, hv weigh the same);
    2. reduced basis B_rb = the N_rb first right singular vectors of M~;
    3. coefficients a = B_rb^T (u - mean) / scale,  reconstruction u = mean + scale (B_rb a).

Ways to compute B_rb:
    method="eig"         EXACT POD by the eigenvectors of a correlation matrix, choosing the
                         smaller one (Allabou et al. 2024, Table 2), with S = M~^T (columns = snapshots):
                             n <= N_w : C = S^T S = M~ M~^T  (n x n)   "method of snapshots"
                                        mode_k = M~^T v_k / sqrt(lambda_k)
                             n >  N_w : C = S S^T = M~^T M~  (N_w x N_w)
                                        mode_k = v_k
                         C is built block by block (M can stay on disk) and needs 8 min(n, N_w)^2
                         bytes (22 500 -> 4 GB). Only the Nrb_max largest eigenpairs are computed.
                         Each mode is signed so that its largest component is positive.
    method="snapshots" / "spatial"   force one of the two correlation matrices.

The energy of mode k is its squared singular value.
"""
import numpy as np


def _blocks(rows, size=2000):
    """Split a list of row indices into blocks (to read the matrix piece by piece)."""
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def _largest_eigenpairs(C, k):
    """trace(C) (= total energy), then the k largest eigenvalues (decreasing, >= 0) and
    eigenvectors of the symmetric matrix C."""
    k = min(k, len(C))
    trace = float(np.trace(C))
    try:
        from scipy.linalg import eigh                    # only the k largest: faster
        eigenvalues, V = eigh(C, subset_by_index=[len(C) - k, len(C) - 1],
                              overwrite_a=True, check_finite=False)
    except ImportError:
        eigenvalues, V = np.linalg.eigh(C)
        eigenvalues, V = eigenvalues[-k:], V[:, -k:]
    return trace, np.clip(eigenvalues[::-1], 0.0, None), V[:, ::-1]


def _fix_signs(B):
    """Sign of each mode such that its largest component (in absolute value) is positive."""
    i = np.argmax(np.abs(B), axis=0)
    return B * np.sign(B[i, np.arange(B.shape[1])])


class POD:
    """Reduced basis computed from some rows of a snapshot matrix.

    n_variables : variables per snapshot (3: h, hu, hv)
    Nrb_max     : number of modes kept
    method      : "eig": exact POD, from the eigenvectors of the smaller of the two
                  correlation matrices; "snapshots" or "spatial" to force one of them.
    """

    def __init__(self, n_variables=3, Nrb_max=100, method="eig"):
        if method not in ("eig", "snapshots", "spatial"):
            raise ValueError(f"unknown POD method: {method}")
        self.n_variables, self.Nrb_max, self.method = n_variables, Nrb_max, method

    # ==========================================================================
    def fit(self, M, rows, normalise=True):
        """Mean, scales and reduced basis from the rows `rows` of M.

        M : matrix (possibly a memory map on disk), or a function returning the rows
            of a list of indices (for matrices computed on the fly, such as residuals).
        normalise=False : no centring and no scaling (used for the error basis B_er).
        """
        rows = np.asarray(rows)
        get = M if callable(M) else (lambda b: np.asarray(M[b], np.float64))
        n_columns = get(rows[:1]).shape[1]
        n_values = n_columns // self.n_variables          # values per variable

        # 1. mean snapshot and one standard deviation per variable
        if normalise:
            total = np.zeros(n_columns)
            for b in _blocks(rows):
                total += get(b).sum(axis=0)
            self.mean = total / len(rows)
            squares = np.zeros(self.n_variables)
            for b in _blocks(rows):
                A = (get(b) - self.mean).reshape(len(b), self.n_variables, -1)
                squares += (A ** 2).sum(axis=(0, 2))
            self.sigma = np.sqrt(squares / (len(rows) * n_values))
        else:
            self.mean, self.sigma = np.zeros(n_columns), np.ones(self.n_variables)
        self.scale = np.repeat(self.sigma, n_values)

        # 2. reduced basis of the centred and scaled matrix
        def read(b):
            return (get(b) - self.mean) / self.scale

        method = self.method
        if method == "eig":
            method = "snapshots" if len(rows) <= n_columns else "spatial"
        self.correlation = method
        if method == "snapshots":
            self._fit_snapshots(read, rows)
        else:
            self._fit_spatial(read, rows, n_columns)
        return self

    def _fit_snapshots(self, read, rows):
        """C = M~ M~^T (n x n), C v_k = lambda_k v_k, mode_k = M~^T v_k / sqrt(lambda_k)."""
        blocks = _blocks(rows)
        starts = np.cumsum([0] + [len(b) for b in blocks])
        C = np.zeros((len(rows), len(rows)))
        for i, bi in enumerate(blocks):
            Ai = read(bi)
            for j in range(i, len(blocks)):
                Cij = Ai @ (Ai if j == i else read(blocks[j])).T
                C[starts[i]:starts[i + 1], starts[j]:starts[j + 1]] = Cij
                C[starts[j]:starts[j + 1], starts[i]:starts[i + 1]] = Cij.T
        self.total_energy, eigenvalues, V = _largest_eigenpairs(C, self.Nrb_max)
        self.Brb = sum(read(b).T @ V[starts[i]:starts[i + 1]] for i, b in enumerate(blocks))
        self.Brb /= np.sqrt(np.clip(eigenvalues, 1e-300, None))
        self.Brb = _fix_signs(self.Brb)
        self.energies = eigenvalues

    def _fit_spatial(self, read, rows, n_columns):
        """C = M~^T M~ (N_w x N_w), C v_k = lambda_k v_k, mode_k = v_k."""
        C = np.zeros((n_columns, n_columns))
        for b in _blocks(rows):
            A = read(b)
            C += A.T @ A
        self.total_energy, eigenvalues, V = _largest_eigenpairs(C, self.Nrb_max)
        self.Brb, self.energies = _fix_signs(V), eigenvalues

    # ==========================================================================
    def n_modes(self, fraction):
        """Modes needed to capture this fraction of the energy (None if more than Nrb_max)."""
        cumulated = np.cumsum(self.energies) / self.total_energy
        return int(np.searchsorted(cumulated, fraction)) + 1 if cumulated[-1] >= fraction else None

    def coefficients(self, U, Nrb=None):
        """Coefficients (n, Nrb) of snapshots U (n, N_w)."""
        return ((np.asarray(U, np.float64) - self.mean) / self.scale) @ self.Brb[:, :Nrb]

    def reconstruct(self, a):
        """Snapshots (n, N_w) from coefficients a (n, Nrb)."""
        return self.mean + self.scale * (a @ self.Brb[:, :a.shape[1]].T)

    # ==========================================================================
    def save(self, path):
        np.savez(path, mean=self.mean, scale=self.scale, sigma=self.sigma,
                 Brb=self.Brb.astype(np.float32), energies=self.energies,
                 total_energy=self.total_energy, n_variables=self.n_variables)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        pod = cls(n_variables=int(data["n_variables"]), Nrb_max=data["Brb"].shape[1])
        pod.mean, pod.scale, pod.sigma = data["mean"], data["scale"], data["sigma"]
        pod.Brb = data["Brb"].astype(np.float64)
        pod.energies, pod.total_energy = data["energies"], float(data["total_energy"])
        return pod
