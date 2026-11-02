"""
Front position from mass conservation (Section 3.5 of the paper).

Under the dilation, the volume of water grows linearly with the front position:

        V_cont(s) = s * A,     A = dy * sum over the rows of integral_0^1 w_h^d(xi) dxi

As long as no water has left the channel, this volume equals the inflow volume
V_in(t; mu) of the hydrograph. Hence the continuous closure

        hat s_f = V_in / A,

followed by a few multiplicative corrections on the exact discrete volume V_disc
(Newton's method with slope V / s):

        s <- s * V_in / V_disc(s)        (3 iterations -> tilde s_f).
"""
import numpy as np

from .registration import to_physical


def discrete_volume(W_h, front, grid):
    """Volume [m3] of the physical depth rebuilt from the reference depth W_h (ny, n_ref)."""
    return to_physical(W_h, front, grid).sum() * grid.dx * grid.dy


def mass_closure(W_h, V_in, grid, iterations=3, details=False):
    """Front positions of n predicted depth profiles.

    W_h  : predicted depths in the reference frame, (n, ny, n_ref) [m]
    V_in : inflow volume V_in(t; mu) of each snapshot, (n,) [m3]

    Returns the fronts (n,). With details=True, returns a dictionary instead:
        s           (n, iterations + 1)  s^(0) = hat s_f (clipped), ..., s^(iterations)
        residual    (n, iterations + 1)  |V_disc(s^(q)) - V_in| / V_in
        area_nonpos (n,)  A <= 0                 (safeguard: s^(0) = L)
        upper_bound (n,)  V_in > L A             (safeguard: s^(0) clipped to L)
        stopped     (n,)  V_disc <= 0 met        (safeguard: last valid iterate kept)
    """
    n = len(V_in)
    area = grid.dy * W_h.mean(axis=-1).sum(axis=-1)
    s_hat = np.where(area > 0, V_in / np.maximum(area, 1e-12), grid.length)   # continuous closure
    s = np.zeros((n, iterations + 1))
    s[:, 0] = np.clip(s_hat, grid.dx, grid.length)
    residual = np.zeros((n, iterations + 1))
    stopped = np.zeros(n, dtype=bool)

    for k in range(n):
        for q in range(iterations + 1):
            if q == iterations and not details:       # last volume only needed for the residual
                break
            volume = discrete_volume(W_h[k], s[k, q], grid)
            residual[k, q] = abs(volume - V_in[k]) / V_in[k]
            if q == iterations:
                break
            if volume <= 0:                           # aberrant prediction: keep the last value
                stopped[k] = True
                s[k, q + 1:] = s[k, q]
                residual[k, q + 1:] = residual[k, q]
                break
            s[k, q + 1] = np.clip(s[k, q] * V_in[k] / volume, grid.dx, grid.length)

    if not details:
        return s[:, -1]
    return dict(s=s, residual=residual, area_nonpos=area <= 0,
                upper_bound=(area > 0) & (s_hat > grid.length), stopped=stopped)
