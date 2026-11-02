"""
High-fidelity solver of the 2D shallow-water equations (Section 4.1 of the paper).

    dh/dt    + div(h u)                    = 0
    d(hu)/dt + div(h u x u + g h^2 / 2 I)  = - g h grad(z) - Manning friction

Scheme: first-order finite volumes, HLL flux, hydrostatic reconstruction of
Audusse et al. (2004) (well balanced, h >= 0), semi-implicit Manning friction,
CFL time step.

Boundaries: x = 0 wall, except the main channel where Q_in(t) enters;
y = 0 and y = width walls; x = length free outflow.

Arrays h, hu, hv have shape (ny, nx): row = y, column = x.
"""
import time

import numpy as np

G = 9.81  # gravity [m/s2]


def velocity(h, q, h_dry):
    """q / h, set to zero in dry cells (h <= h_dry)."""
    return np.where(h > h_dry, q / np.maximum(h, h_dry), 0.0)


def hll_flux(hL, qnL, qtL, zL, hR, qnR, qtR, zR, h_dry):
    """Flux between a left state L and a right state R (qn normal, qt tangential discharge).

    Returns: mass flux, normal momentum flux seen from the left and from the right cell
    (they differ by the hydrostatic correction), tangential momentum flux, largest wave speed.
    """
    unL, unR = velocity(hL, qnL, h_dry), velocity(hR, qnR, h_dry)
    utL, utR = velocity(hL, qtL, h_dry), velocity(hR, qtR, h_dry)

    # hydrostatic reconstruction (Audusse et al. 2004)
    zs = np.maximum(zL, zR)
    hLs = np.maximum(0.0, hL + zL - zs)
    hRs = np.maximum(0.0, hR + zR - zs)

    # HLL flux of the reconstructed states
    cL, cR = np.sqrt(G * hLs), np.sqrt(G * hRs)
    SL = np.minimum(unL - cL, unR - cR)
    SR = np.maximum(unL + cL, unR + cR)
    F1L, F1R = hLs * unL, hRs * unR
    F2L = hLs * unL ** 2 + 0.5 * G * hLs ** 2
    F2R = hRs * unR ** 2 + 0.5 * G * hRs ** 2
    d = np.where(SR - SL > 1e-12, SR - SL, 1e-12)
    F1 = (SR * F1L - SL * F1R + SL * SR * (hRs - hLs)) / d
    F2 = (SR * F2L - SL * F2R + SL * SR * (hRs * unR - hLs * unL)) / d
    F1 = np.where(SL >= 0, F1L, np.where(SR <= 0, F1R, F1))
    F2 = np.where(SL >= 0, F2L, np.where(SR <= 0, F2R, F2))

    both_dry = (hLs <= 0) & (hRs <= 0)
    F1 = np.where(both_dry, 0.0, F1)
    F2 = np.where(both_dry, 0.0, F2)

    Ft = F1 * np.where(F1 >= 0, utL, utR)                  # upwind tangential momentum
    F2_left = F2 + 0.5 * G * (hL ** 2 - hLs ** 2)          # hydrostatic corrections
    F2_right = F2 + 0.5 * G * (hR ** 2 - hRs ** 2)
    speed = np.maximum(np.abs(SL), np.abs(SR))
    return F1, F2_left, F2_right, Ft, speed


class ShallowWaterSolver:
    """Finite volumes on a straight compound channel (main channel between two floodplains)."""

    def __init__(self, length, width, nx, ny, channel, bed_slope, bank_height,
                 manning_channel, manning_floodplain,
                 cfl=0.45, h_dry=1e-3, h_front=0.05, dt_max=2.0):
        self.nx, self.ny = nx, ny
        self.dx, self.dy = length / nx, width / ny
        self.cfl, self.h_dry, self.h_front, self.dt_max = cfl, h_dry, h_front, dt_max

        # cell centres, bed elevation z and Manning coefficient
        self.x = (np.arange(nx) + 0.5) * self.dx
        self.y = (np.arange(ny) + 0.5) * self.dy
        X, Y = np.meshgrid(self.x, self.y)
        in_channel = (Y > channel[0]) & (Y < channel[1])
        self.channel_mask = in_channel
        self.z = bed_slope * (length - X) + np.where(in_channel, 0.0, bank_height)
        self.manning = np.where(in_channel, manning_channel, manning_floodplain)

        self.inflow_rows = in_channel[:, 0]                       # where Q_in enters
        self.inflow_width = self.inflow_rows.sum() * self.dy
        self.front_row = ny // 2                                  # channel centre line

        # bed of the ghost cells; downstream, the slope is extended
        self.z_ghost = np.pad(self.z, 1, mode="edge")
        self.z_ghost[:, -1] = self.z_ghost[:, -2] - bed_slope * self.dx

    def volume(self, h):
        """Volume of water [m3]."""
        return h.sum() * self.dx * self.dy

    def front_position(self, h):
        """Downstream edge of the last cell with h > h_front on the centre line [m]."""
        wet = np.flatnonzero(h[self.front_row] > self.h_front)
        return self.x[wet[-1]] + 0.5 * self.dx if wet.size else 0.0

    # --------------------------------------------------------------------------
    def step(self, h, hu, hv, q_in, dt_max):
        """One time step. Returns h, hu, hv, dt and the volume that left the domain."""
        dx, dy, rows, h_dry = self.dx, self.dy, self.inflow_rows, self.h_dry

        # ghost cells: walls (normal discharge reversed), copied values downstream
        H, HU, HV = (np.pad(a, 1, mode="edge") for a in (h, hu, hv))
        HU[:, 0] = -HU[:, 1]
        HV[0, :] = -HV[1, :]
        HV[-1, :] = -HV[-2, :]
        Z = self.z_ghost

        # fluxes through the interfaces normal to x
        Fx_h, Fx_l, Fx_r, Fx_t, sx = hll_flux(
            H[1:-1, :-1], HU[1:-1, :-1], HV[1:-1, :-1], Z[1:-1, :-1],
            H[1:-1, 1:], HU[1:-1, 1:], HV[1:-1, 1:], Z[1:-1, 1:], h_dry)

        # inflow: discharge per unit width imposed at x = 0 in the main channel
        q = q_in / self.inflow_width
        h_crit = (q ** 2 / G) ** (1.0 / 3.0)
        h_b = np.maximum(h[rows, 0], h_crit)
        Fx_h[rows, 0] = q
        Fx_r[rows, 0] = q ** 2 / h_b + 0.5 * G * h_b ** 2
        Fx_t[rows, 0] = 0.0
        s_in = q / max(h_crit, 1e-12) + np.sqrt(G * h_crit)

        # fluxes through the interfaces normal to y (normal and tangential swapped)
        Fy_h, Fy_l, Fy_r, Fy_t, sy = hll_flux(
            H[:-1, 1:-1], HV[:-1, 1:-1], HU[:-1, 1:-1], Z[:-1, 1:-1],
            H[1:, 1:-1], HV[1:, 1:-1], HU[1:, 1:-1], Z[1:, 1:-1], h_dry)

        # CFL time step
        dt = self.cfl / (max(sx.max(), s_in) / dx + max(sy.max(), 1e-8) / dy)
        dt = min(dt, self.dt_max, dt_max)

        # finite-volume update
        h_new = h - dt / dx * (Fx_h[:, 1:] - Fx_h[:, :-1]) - dt / dy * (Fy_h[1:, :] - Fy_h[:-1, :])
        hu_new = hu - dt / dx * (Fx_l[:, 1:] - Fx_r[:, :-1]) - dt / dy * (Fy_t[1:, :] - Fy_t[:-1, :])
        hv_new = hv - dt / dx * (Fx_t[:, 1:] - Fx_t[:, :-1]) - dt / dy * (Fy_l[1:, :] - Fy_r[:-1, :])
        h_new[h_new < 0.0] = 0.0                                 # round-off only

        # Manning friction, semi-implicit
        u, v = velocity(h_new, hu_new, h_dry), velocity(h_new, hv_new, h_dry)
        speed = np.sqrt(u ** 2 + v ** 2)
        coef = 1.0 + dt * G * self.manning ** 2 * speed / np.maximum(h_new, h_dry) ** (4.0 / 3.0)
        hu_new /= coef
        hv_new /= coef
        dry = h_new <= h_dry
        hu_new[dry] = 0.0
        hv_new[dry] = 0.0

        v_out = Fx_h[:, -1].sum() * dy * dt
        return h_new, hu_new, hv_new, dt, v_out

    # --------------------------------------------------------------------------
    def run(self, hydrograph, t_end, dt_output, h0=None, hu0=None, hv0=None):
        """Simulate one scenario from a dry bed; one snapshot every dt_output seconds.
        h0, hu0, hv0: other initial state (used by the verification tests).

        Returns a dictionary: t, h, hu, hv (nt, ny, nx), front, q_in, q_out,
        mass_error (relative), n_steps, cpu_time.
        """
        start = time.time()
        h = np.zeros((self.ny, self.nx)) if h0 is None else np.array(h0, dtype=float)
        hu = np.zeros_like(h) if hu0 is None else np.array(hu0, dtype=float)
        hv = np.zeros_like(h) if hv0 is None else np.array(hv0, dtype=float)
        volume_start = self.volume(h)

        t_out = np.arange(0.0, t_end + 1e-9, dt_output)
        nt = len(t_out)
        H = np.zeros((nt, self.ny, self.nx), np.float32)
        HU, HV = np.zeros_like(H), np.zeros_like(H)
        front, q_in, q_out = np.zeros(nt), np.zeros(nt), np.zeros(nt)
        H[0], HU[0], HV[0] = h, hu, hv
        q_in[0] = hydrograph.discharge(0.0)
        front[0] = self.front_position(h)

        t, i, n_steps = 0.0, 1, 0
        volume_in = volume_out = 0.0
        while i < nt:
            q = float(hydrograph.discharge(t))
            h, hu, hv, dt, v_out = self.step(h, hu, hv, q, t_out[i] - t)
            t += dt
            n_steps += 1
            volume_in += q * dt
            volume_out += v_out
            if t >= t_out[i] - 1e-9:                             # save a snapshot
                H[i], HU[i], HV[i] = h, hu, hv
                q_in[i] = hydrograph.discharge(t)
                q_out[i] = v_out / dt
                front[i] = self.front_position(h)
                i += 1

        balance = volume_start + volume_in - volume_out          # initial + in - out
        mass_error = (self.volume(h) - balance) / max(balance, 1e-12)
        return dict(t=t_out, h=H, hu=HU, hv=HV, front=front, q_in=q_in, q_out=q_out,
                    mass_error=mass_error, n_steps=n_steps, cpu_time=time.time() - start)
