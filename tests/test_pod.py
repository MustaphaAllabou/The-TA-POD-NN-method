"""
Test of the exact POD (tapodnn/pod.py) against a direct SVD by NumPy.

The POD of the paper is computed from the smaller of the two correlation matrices, built
block by block, with only the largest eigenpairs (Section 3.1). On a small matrix, where the
SVD of the snapshot matrix can be computed directly, both must give the same energies and the
same modes:
    S~ = Xi Sigma V^T,   S~^T S~ = V Sigma^2 V^T,   S~ S~^T = Xi Sigma^2 Xi^T.

    python tests/test_pod.py        (a few seconds, no other file needed)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tapodnn.pod import POD  # noqa: E402


def check(name, condition):
    print(f"  {'OK  ' if condition else 'FAIL'} {name}")
    return bool(condition)


def main():
    rng = np.random.default_rng(1)
    M = rng.random((600, 3 * 40)) @ rng.random((3 * 40, 3 * 40))     # 600 snapshots, 3 variables
    rows = np.sort(rng.choice(600, 450, replace=False))               # the "training" snapshots
    n_modes = 30
    ok = True
    for normalise in (True, False):
        print(f"with{'' if normalise else 'out'} centring and scaling:")
        ref = POD(Nrb_max=n_modes, method="snapshots").fit(M, rows, normalise=normalise)
        S = (M[rows] - ref.mean) / ref.scale                           # same centring and scaling
        _, s, Vt = np.linalg.svd(S, full_matrices=False)               # direct SVD
        for method in ("snapshots", "spatial"):
            P = POD(Nrb_max=n_modes, method=method).fit(lambda b: M[b], rows, normalise=normalise)
            print(f" correlation matrix: {method}")
            ok &= check("energies = squared singular values",
                        np.allclose(P.energies, s[:n_modes] ** 2, rtol=1e-8))
            ok &= check("total energy = trace", np.isclose(P.total_energy, (s ** 2).sum(), rtol=1e-10))
            ok &= check("same modes (up to their signs)",
                        np.allclose(np.abs(P.Brb), np.abs(Vt[:n_modes].T), atol=1e-8))
            k = np.argmax(np.abs(P.Brb), axis=0)
            ok &= check("largest component of each mode positive",
                        np.all(P.Brb[k, np.arange(n_modes)] > 0))
    a = ref.coefficients(M[:50], 10)
    ok &= check("coefficients of a reconstruction = coefficients",
                np.allclose(ref.coefficients(ref.reconstruct(a), 10), a, atol=1e-8))
    print("ALL OK" if ok else "SOME FAILURES")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
